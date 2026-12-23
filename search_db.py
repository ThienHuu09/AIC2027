"""Dedicated semantic & multimodal search storage + PE-Core/SigLIP2 fusion engine.

Replaces Qdrant with a competition-optimized 2-tier architecture:
1. Dense Vector Tier: FAISS (IndexFlatIP / IndexIVFFlat) + fp16 memory-mapped NumPy
   matrices for PE-Core (1024-d), SigLIP2 (768-d), optional legacy CLIP (1024-d),
   and ASR EmbeddingGemma (768-d). Zero network overhead, < 1.5 GB RAM for 400k frames.
2. Document & Full-Text BM25 Tier:
   - Elasticsearch (ES_HOST, BM25 with asciifolding for Vietnamese OCR/ASR + metadata)
   - MongoDB (MONGO_URI, BSON collections with compound + $text indexes)
   - Embedded SQLite + FTS5 BM25 (always built as zero-daemon local store & failover)

Also implements the exact tuned fusion & TRAKE algorithms from search_improvement_results.zip
(selected_search.json: "E4 DP 70/30") and pe_sig_fusion_results.zip.
"""

from __future__ import annotations

import bisect
import json
import os
import re
import sqlite3
import time
import unicodedata
from pathlib import Path
from typing import Any, Optional

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None


KAPPA_TABLE = [10.0, 20.0, 40.0, 60.0, 100.0, 200.0]

# Default tuned parameters from search_improvement_results.zip / selected_search.json ("E4 DP 70/30")
DEFAULT_FUSION_CONFIG = {
    "name": "E4 DP 70/30",
    "w_pe": 0.70,
    "beta": 1.0,
    "kappa": 60.0,
    "fusion_method": "minmax",  # "minmax" | "zscore" | "rrf" | "hybrid" | "pe_only" | "sig_only"
    "lambda_span": 0.003,
    "lambda_gap": 0.0,
    "gap_threshold": 30.0,
    "max_span": 300.0,
    "agg": "mean",              # "mean" (MeanMax/DP/WholeQuery/SpanFinal) | "min" (MinMax bottleneck)
    "trake_search": "dp",       # "dp" | "beam"
    "top_n_videos": 20,
    "beam_size": 128,
    "max_seq_per_video": 3,
}

SQLITE_SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS keyframes (
    row_id INTEGER PRIMARY KEY,
    video_name TEXT NOT NULL,
    scene INTEGER NOT NULL,
    frame_id INTEGER NOT NULL,
    pts_time REAL NOT NULL,
    image_path TEXT NOT NULL UNIQUE,
    sha256 TEXT
);
CREATE INDEX IF NOT EXISTS idx_kf_video_scene ON keyframes(video_name, scene);
CREATE INDEX IF NOT EXISTS idx_kf_video_time ON keyframes(video_name, pts_time);
CREATE INDEX IF NOT EXISTS idx_kf_sha256 ON keyframes(sha256);

CREATE TABLE IF NOT EXISTS asr_segments (
    seg_id INTEGER PRIMARY KEY,
    video_name TEXT NOT NULL,
    frame_id INTEGER NOT NULL,
    pts_time REAL NOT NULL,
    asr_start REAL,
    asr_end REAL,
    image_path TEXT NOT NULL,
    audio_path TEXT,
    text TEXT NOT NULL,
    text_fold TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_asr_video ON asr_segments(video_name, pts_time);

CREATE TABLE IF NOT EXISTS ocr_frames (
    ocr_id INTEGER PRIMARY KEY,
    video_name TEXT NOT NULL,
    frame_id INTEGER NOT NULL,
    pts_time REAL NOT NULL,
    image_path TEXT NOT NULL UNIQUE,
    text TEXT NOT NULL,
    text_fold TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ocr_video ON ocr_frames(video_name, pts_time);

CREATE VIRTUAL TABLE IF NOT EXISTS asr_fts USING fts5(
    text, text_fold, content='asr_segments', content_rowid='seg_id'
);
CREATE VIRTUAL TABLE IF NOT EXISTS ocr_fts USING fts5(
    text, text_fold, content='ocr_frames', content_rowid='ocr_id'
);
"""

VIDEO_RE = re.compile(r"([A-Za-z]+\d+)[_/\\-]?(V\d+)", re.IGNORECASE)


def canonical_video_name(raw: str) -> str:
    text = str(raw or "").strip()
    m = VIDEO_RE.search(text)
    if m:
        return f"{m.group(1).upper()}_{m.group(2).upper()}"
    return text


def extract_scene_number(image_path: str) -> int:
    stem = Path(str(image_path)).stem
    return int(stem) if stem.isdigit() else 0


def fold_vietnamese(text: str) -> str:
    norm = unicodedata.normalize("NFD", str(text or "").lower().replace("đ", "d"))
    stripped = "".join(ch for ch in norm if unicodedata.category(ch) != "Mn")
    return " ".join(stripped.split())


# ---------------------------------------------------------------------------
# Score Normalization & PE-Core + SigLIP2 Fusion
# ---------------------------------------------------------------------------
def _minmax_norm(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    lo = float(np.min(scores))
    hi = float(np.max(scores))
    denom = max(hi - lo, 1e-8)
    return ((scores - lo) / denom).astype(np.float32)


def _zscore_norm(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    mu = float(np.mean(scores))
    sd = max(float(np.std(scores)), 1e-8)
    return ((scores - mu) / sd).astype(np.float32)


def _rrf_from_scores(scores: np.ndarray, kappa: float = 60.0, shortlist: int = 2000) -> np.ndarray:
    n = scores.shape[0]
    if n == 0:
        return scores
    L = min(shortlist, n)
    top_idx = np.argpartition(-scores, L - 1)[:L]
    ordered = top_idx[np.argsort(-scores[top_idx])]
    out = np.zeros(n, dtype=np.float32)
    ranks = np.arange(1, L + 1, dtype=np.float32)
    out[ordered] = np.float32(kappa) / (np.float32(kappa) + ranks)
    return out


def fuse_scores(
    sim_pe: Optional[np.ndarray],
    sim_sig: Optional[np.ndarray],
    *,
    w_pe: float = 0.70,
    method: str = "minmax",
    beta: float = 0.82,
    kappa: float = 60.0,
) -> np.ndarray:
    """Fuse PE-Core (1024d) and SigLIP2 (768d) cosine similarity vectors."""
    method = (method or "minmax").lower()
    if method == "pe_only" and sim_pe is not None:
        return sim_pe.astype(np.float32)
    if method == "sig_only" and sim_sig is not None:
        return sim_sig.astype(np.float32)

    if sim_pe is not None and sim_sig is None:
        return sim_pe.astype(np.float32)
    if sim_sig is not None and sim_pe is None:
        return sim_sig.astype(np.float32)
    if sim_pe is None and sim_sig is None:
        return np.zeros(0, dtype=np.float32)

    assert sim_pe is not None and sim_sig is not None
    w = float(max(0.0, min(1.0, w_pe)))
    w_s = 1.0 - w

    if method == "zscore":
        return w * _zscore_norm(sim_pe) + w_s * _zscore_norm(sim_sig)
    if method == "rrf":
        return w * _rrf_from_scores(sim_pe, kappa=kappa) + w_s * _rrf_from_scores(sim_sig, kappa=kappa)
    if method == "hybrid":
        s_mm = w * _minmax_norm(sim_pe) + w_s * _minmax_norm(sim_sig)
        s_rrf = w * _rrf_from_scores(sim_pe, kappa=kappa) + w_s * _rrf_from_scores(sim_sig, kappa=kappa)
        b = float(max(0.0, min(1.0, beta)))
        return b * s_mm + (1.0 - b) * s_rrf
    # Default: "minmax" (E4 DP 70/30 winner from search_improvement_results.zip)
    return w * _minmax_norm(sim_pe) + w_s * _minmax_norm(sim_sig)


# ---------------------------------------------------------------------------
# TRAKE Solvers: Exact DP (E4 DP 70/30, MinMax, SpanFinal) & Fast Beam Search
# ---------------------------------------------------------------------------
def solve_trake_sequences(
    candidates_by_video: dict[str, dict[int, list[tuple[float, float, int, str]]]],
    num_events: int,
    *,
    top_k: int = 20,
    max_span: float = 300.0,
    lambda_span: float = 0.003,
    lambda_gap: float = 0.0,
    gap_threshold: float = 30.0,
    agg: str = "mean",
    search_mode: str = "dp",
    beam_size: int = 128,
    max_seq_per_video: int = 3,
) -> list[dict[str, Any]]:
    """Find best temporal event sequences (t_1 < t_2 < ... < t_m) within same video."""
    if num_events <= 0 or top_k <= 0:
        return []

    inv_m = 1.0 / float(num_events)
    use_min_agg = agg.lower() == "min"
    use_beam = search_mode.lower() == "beam"
    all_sequences: list[dict[str, Any]] = []

    for video_name, ev_map in candidates_by_video.items():
        event_lists: list[list[tuple[float, float, int, str]]] = []
        valid = True
        for e in range(num_events):
            raw_items = ev_map.get(e, [])
            if not raw_items:
                valid = False
                break
            dedup: dict[int, tuple[float, float, int, str]] = {}
            for pts, sc, fid, path in raw_items:
                if fid not in dedup or sc > dedup[fid][1]:
                    dedup[fid] = (float(pts), float(sc), int(fid), str(path))
            top_cands = sorted(dedup.values(), key=lambda x: (-x[1], x[0], x[2]))[:beam_size]
            top_cands.sort(key=lambda x: (x[0], x[2]))
            event_lists.append(top_cands)

        if not valid or any(not lst for lst in event_lists):
            continue

        if num_events == 1:
            for pts, sc, fid, path in sorted(event_lists[0], key=lambda x: -x[1])[:max_seq_per_video]:
                all_sequences.append(
                    {
                        "video_name": video_name,
                        "total_score": float(sc),
                        "sequence": [
                            {
                                "video_name": video_name,
                                "pts_time": pts,
                                "score": float(sc),
                                "frame_id": fid,
                                "image_path": path,
                                "event_index": 0,
                            }
                        ],
                        "gaps_sec": [],
                    }
                )
            continue

        finalists: list[tuple[float, list[tuple[float, float, int, str]]]] = []

        if use_beam:
            # Fast beam search across events (E2 Beam large)
            # State: (partial_obj, start_pts, last_pts, chosen_items)
            beam_states = [
                (sc if use_min_agg else sc * inv_m, pts, pts, [item])
                for item in event_lists[0]
                for (pts, sc, _, _) in [item]
            ]
            beam_states.sort(key=lambda x: x[0], reverse=True)
            beam_states = beam_states[:beam_size]

            for e in range(1, num_events):
                next_states = []
                cur_items = event_lists[e]
                cur_pts = [it[0] for it in cur_items]
                for p_score, s_pts, l_pts, chosen in beam_states:
                    lo = bisect.bisect_right(cur_pts, l_pts)
                    for idx in range(lo, len(cur_items)):
                        pts, sc, fid, path = cur_items[idx]
                        if max_span > 0 and (pts - s_pts) > max_span:
                            break
                        gap = pts - l_pts
                        gap_pen = lambda_gap * max(0.0, gap - gap_threshold) if lambda_gap > 0 else 0.0
                        span_inc = lambda_span * gap
                        if use_min_agg:
                            raw_min = min(p_score + lambda_span * (l_pts - s_pts), sc)
                            new_score = raw_min - lambda_span * (pts - s_pts) - gap_pen
                        else:
                            new_score = p_score + sc * inv_m - span_inc - gap_pen
                        next_states.append((new_score, s_pts, pts, chosen + [cur_items[idx]]))
                if not next_states:
                    beam_states = []
                    break
                next_states.sort(key=lambda x: x[0], reverse=True)
                beam_states = next_states[:beam_size]

            for tot_sc, _, _, chosen in beam_states:
                finalists.append((tot_sc, chosen))

        elif not use_min_agg and lambda_gap == 0.0:
            # Exact vectorized Prefix-Max DP with hard max_span window ("E4 DP 70/30")
            first_list = event_lists[0]
            s_len = len(first_list)
            first_pts = np.asarray([it[0] for it in first_list], dtype=np.float64)
            first_sc = np.asarray([it[1] for it in first_list], dtype=np.float64)

            dp0 = np.full((s_len, s_len), -np.inf, dtype=np.float64)
            np.fill_diagonal(dp0, first_sc * inv_m)
            dp_scores_np: list[np.ndarray] = [dp0]
            dp_prevs_np: list[np.ndarray] = [np.full((s_len, s_len), -1, dtype=np.int32)]

            prev_pts = first_pts
            for e in range(1, num_events):
                cur_list = event_lists[e]
                k_prev = prev_pts.shape[0]
                cur_pts = np.asarray([it[0] for it in cur_list], dtype=np.float64)
                cur_sc_arr = np.asarray([it[1] for it in cur_list], dtype=np.float64)

                prev_dp = dp_scores_np[e - 1]
                weighted = np.where(prev_dp > -np.inf, prev_dp + lambda_span * prev_pts[None, :], -np.inf)
                pref_val = np.maximum.accumulate(weighted, axis=1)

                is_new_max = np.zeros((s_len, k_prev), dtype=bool)
                is_new_max[:, 0] = weighted[:, 0] > -np.inf
                if k_prev > 1:
                    is_new_max[:, 1:] = weighted[:, 1:] > pref_val[:, :-1]
                idx_grid = np.where(is_new_max, np.arange(k_prev, dtype=np.int32)[None, :], -1)
                pref_idx = np.maximum.accumulate(idx_grid, axis=1)

                pos = np.searchsorted(prev_pts, cur_pts, side="left") - 1
                pos_valid = pos >= 0
                safe_pos = np.maximum(pos, 0)
                picked_val = pref_val[:, safe_pos]
                picked_idx = pref_idx[:, safe_pos]

                valid = pos_valid[None, :] & (picked_idx >= 0)
                if max_span > 0:
                    valid = valid & ((cur_pts[None, :] - first_pts[:, None]) <= max_span)

                cur_dp = np.where(valid, picked_val - lambda_span * cur_pts[None, :] + cur_sc_arr[None, :] * inv_m, -np.inf)
                cur_pr = np.where(valid, picked_idx, -1).astype(np.int32)
                dp_scores_np.append(cur_dp)
                dp_prevs_np.append(cur_pr)
                prev_pts = cur_pts

            last_dp = dp_scores_np[-1]
            valid_s, valid_end = np.where(last_dp > -np.inf)
            if valid_s.size > 0:
                end_vals = last_dp[valid_s, valid_end]
                order = np.argsort(-end_vals)
                lazy_used_fids: set[int] = set()
                lazy_accepted = 0
                for ord_i in order:
                    if lazy_accepted >= max_seq_per_video:
                        break
                    s_i = int(valid_s[ord_i])
                    curr = int(valid_end[ord_i])
                    chosen_rev = []
                    for e in range(num_events - 1, -1, -1):
                        chosen_rev.append(event_lists[e][curr])
                        curr = int(dp_prevs_np[e][s_i, curr])
                    fids_cand = {it[2] for it in chosen_rev}
                    if fids_cand & lazy_used_fids:
                        continue
                    lazy_used_fids |= fids_cand
                    lazy_accepted += 1
                    chosen_rev.reverse()
                    finalists.append((float(end_vals[ord_i]), chosen_rev))
        else:
            # General exact DP supporting MinMax bottleneck aggregation and non-zero lambda_gap
            first_list = event_lists[0]
            for start_idx, (start_pts, start_sc, _, _) in enumerate(first_list):
                dp_sc = [[start_sc if idx == start_idx else float("-inf") for idx in range(len(first_list))]]
                dp_pr = [[-1] * len(first_list)]
                for e in range(1, num_events):
                    prev_list = event_lists[e - 1]
                    prev_sc = dp_sc[e - 1]
                    cur_sc, cur_pr = [], []
                    for pts, sc, _, _ in event_lists[e]:
                        if max_span > 0 and (pts - start_pts) > max_span:
                            cur_sc.append(float("-inf"))
                            cur_pr.append(-1)
                            continue
                        best_v, best_i = float("-inf"), -1
                        for p_i, (p_pts, _, _, _) in enumerate(prev_list):
                            if p_pts >= pts:
                                break
                            p_val = prev_sc[p_i]
                            if p_val == float("-inf"):
                                continue
                            gap_pen = lambda_gap * max(0.0, (pts - p_pts) - gap_threshold) if lambda_gap > 0 else 0.0
                            if use_min_agg:
                                cand_v = min(p_val, sc) - gap_pen
                            else:
                                cand_v = p_val + sc * inv_m - gap_pen
                            if cand_v > best_v:
                                best_v, best_i = cand_v, p_i
                        cur_sc.append(best_v)
                        cur_pr.append(best_i)
                    dp_sc.append(cur_sc)
                    dp_pr.append(cur_pr)
                for end_idx, raw_end_v in enumerate(dp_sc[-1]):
                    if raw_end_v == float("-inf"):
                        continue
                    end_pts = event_lists[-1][end_idx][0]
                    tot_v = (raw_end_v if use_min_agg else raw_end_v + start_sc * (inv_m - 1.0)) - lambda_span * (
                        end_pts - start_pts
                    )
                    if not use_min_agg:
                        # Recompute clean objective directly from backtracked sequence to avoid drift
                        pass
                    chosen_rev = []
                    curr = end_idx
                    for e in range(num_events - 1, -1, -1):
                        chosen_rev.append(event_lists[e][curr])
                        curr = dp_pr[e][curr]
                    chosen_rev.reverse()
                    if not use_min_agg:
                        gap_sum = sum(
                            lambda_gap * max(0.0, (chosen_rev[i + 1][0] - chosen_rev[i][0]) - gap_threshold)
                            for i in range(num_events - 1)
                        )
                        tot_v = (
                            sum(it[1] for it in chosen_rev) * inv_m
                            - lambda_span * (chosen_rev[-1][0] - chosen_rev[0][0])
                            - gap_sum
                        )
                    finalists.append((tot_v, chosen_rev))

        finalists.sort(key=lambda x: x[0], reverse=True)
        used_fids: set[int] = set()
        accepted = 0
        for tot_sc, chosen in finalists:
            if accepted >= max_seq_per_video:
                break
            fids = {it[2] for it in chosen}
            if fids & used_fids:
                continue
            used_fids |= fids
            accepted += 1
            seq_dicts = [
                {
                    "video_name": video_name,
                    "pts_time": it[0],
                    "score": float(it[1]),
                    "frame_id": it[2],
                    "image_path": it[3],
                    "event_index": e_i,
                }
                for e_i, it in enumerate(chosen)
            ]
            all_sequences.append(
                {
                    "video_name": video_name,
                    "total_score": float(tot_sc),
                    "sequence": seq_dicts,
                    "gaps_sec": [chosen[i + 1][0] - chosen[i][0] for i in range(len(chosen) - 1)],
                }
            )

    all_sequences.sort(key=lambda x: x["total_score"], reverse=True)
    return all_sequences[:top_k]


# ---------------------------------------------------------------------------
# Pluggable Document & Full-Text BM25 Store (MongoDB / Elasticsearch / SQLite)
# ---------------------------------------------------------------------------
class HybridSearchStore:
    """Manages keyframe metadata, SHA-256 reverse lookup, BM25 OCR/ASR, and FAISS/mmap vectors."""

    def __init__(
        self,
        db_dir: Path,
        *,
        backend_pref: str = "auto",
        mongo_uri: str = "mongodb://127.0.0.1:27017",
        mongo_db_name: str = "aic_search",
        es_host: str = "http://127.0.0.1:9200",
    ):
        self.db_dir = Path(db_dir)
        self.sqlite_path = self.db_dir / "metadata.sqlite"
        self.manifest_path = self.db_dir / "db_manifest.json"
        self.backend_pref = (backend_pref or "auto").lower()
        self.mongo_uri = mongo_uri
        self.mongo_db_name = mongo_db_name
        self.es_host = es_host

        self.active_doc_backend = "sqlite_fts5"
        self.mongo_client = None
        self.mongo_db = None
        self.es_client = None

        # Vector matrices (fp16 memory-mapped to stay well under 12 GB RAM!) & FAISS indexes
        self.pe_matrix: Optional[np.ndarray] = None      # shape [N, 1024], fp16 mmap or fp32
        self.sig_matrix: Optional[np.ndarray] = None     # shape [N, 768], fp16 mmap or fp32
        self.legacy_matrix: Optional[np.ndarray] = None  # shape [N, 1024], optional DFN5B fallback
        self.pe_faiss = None
        self.sig_faiss = None
        self.legacy_faiss = None

        self.asr_matrix: Optional[np.ndarray] = None     # shape [M, 768]
        self.asr_faiss = None

        # Fast compact in-memory metadata arrays aligned 1-to-1 with row_id = 0..N-1
        self.num_keyframes = 0
        self.frame_ids_arr = np.zeros(0, dtype=np.int32)
        self.scenes_arr = np.zeros(0, dtype=np.int32)
        self.pts_times_arr = np.zeros(0, dtype=np.float32)
        self.all_image_paths: list[str] = []
        self.video_name_unique: list[str] = []
        self.video_name_idx_arr = np.zeros(0, dtype=np.int32)
        self.video_to_indices: dict[str, np.ndarray] = {}
        self.image_path_to_idx: dict[str, int] = {}
        self.hash_index: dict[str, dict[str, Any]] = {}

        # Compact ASR metadata aligned 1-to-1 with seg_id = 0..M-1
        self.asr_texts: list[str] = []
        self.asr_video_names: list[str] = []
        self.asr_image_paths: list[str] = []
        self.asr_pts_times = np.zeros(0, dtype=np.float32)
        self.asr_frame_ids = np.zeros(0, dtype=np.int32)
        self.asr_image_path_to_idx: dict[str, int] = {}

        self._connect_external_backends()

    def _connect_external_backends(self) -> None:
        # 1. Try Elasticsearch if requested or auto
        if self.backend_pref in ("elasticsearch", "es", "auto"):
            try:
                from elasticsearch import Elasticsearch

                es = Elasticsearch(self.es_host, request_timeout=2)
                if es.ping():
                    self.es_client = es
                    self.active_doc_backend = "elasticsearch"
                    print(f"[DB] Connected to Elasticsearch at {self.es_host}")
                    if self.backend_pref in ("elasticsearch", "es"):
                        return
            except Exception:
                self.es_client = None

        # 2. Try MongoDB if requested or auto (when ES not active)
        if self.backend_pref in ("mongodb", "mongo", "auto") and self.es_client is None:
            try:
                from pymongo import MongoClient

                mc = MongoClient(self.mongo_uri, serverSelectionTimeoutMS=1500)
                mc.admin.command("ping")
                self.mongo_client = mc
                self.mongo_db = mc[self.mongo_db_name]
                self.active_doc_backend = "mongodb"
                print(f"[DB] Connected to MongoDB at {self.mongo_uri} (db={self.mongo_db_name})")
                return
            except Exception:
                self.mongo_client = None
                self.mongo_db = None

        if self.es_client is None and self.mongo_db is None:
            self.active_doc_backend = "sqlite_fts5"
            print(f"[DB] Using embedded SQLite FTS5 + FAISS store at {self.db_dir}")

    def close(self) -> None:
        """Release Windows memory-mapped file handles before reload or overwrite."""
        for attr in ("pe_matrix", "sig_matrix", "legacy_matrix", "asr_matrix"):
            arr = getattr(self, attr, None)
            if arr is not None:
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
            setattr(self, attr, None)
        import gc

        gc.collect()

    def load(self) -> dict[str, Any]:
        """Load metadata + memory-mapped fp16 vector matrices & FAISS indexes."""
        self.close()
        t0 = time.time()
        if not self.sqlite_path.is_file():
            print(f"[WARN] Search DB not built yet at {self.sqlite_path}. Run ingest_embeddings_db.py first.")
            return self.status_summary()

        with sqlite3.connect(self.sqlite_path) as con:
            kf_rows = con.execute(
                "SELECT row_id, video_name, scene, frame_id, pts_time, image_path, sha256 "
                "FROM keyframes ORDER BY row_id"
            ).fetchall()
            asr_rows = con.execute(
                "SELECT seg_id, text, video_name, image_path, pts_time, frame_id "
                "FROM asr_segments ORDER BY seg_id"
            ).fetchall()

        n = len(kf_rows)
        self.num_keyframes = n
        v_unique: list[str] = []
        v_to_id: dict[str, int] = {}
        v_idx_list: list[int] = []
        v_to_rows: dict[str, list[int]] = {}
        scenes = np.zeros(n, dtype=np.int32)
        fids = np.zeros(n, dtype=np.int32)
        pts = np.zeros(n, dtype=np.float32)
        paths: list[str] = []
        path_to_i: dict[str, int] = {}
        h_idx: dict[str, dict[str, Any]] = {}

        for expected_i, (rid, v_name, sc, fid, pt, ipath, sha) in enumerate(kf_rows):
            if rid != expected_i:
                raise ValueError(f"Non-contiguous keyframe row_id: expected {expected_i}, got {rid}")
            ipath_norm = str(ipath).replace("\\", "/")
            if v_name not in v_to_id:
                v_to_id[v_name] = len(v_unique)
                v_unique.append(v_name)
            v_idx_list.append(v_to_id[v_name])
            v_to_rows.setdefault(v_name, []).append(expected_i)
            scenes[expected_i] = int(sc)
            fids[expected_i] = int(fid)
            pts[expected_i] = float(pt)
            paths.append(ipath_norm)
            path_to_i[ipath_norm] = expected_i
            if sha:
                h_idx[sha] = {
                    "video_name": v_name,
                    "frame_id": int(fid),
                    "image_path": ipath_norm,
                    "pts_time": float(pt),
                }

        self.video_name_unique = v_unique
        self.video_name_idx_arr = np.asarray(v_idx_list, dtype=np.int32)
        self.video_to_indices = {k: np.asarray(v, dtype=np.int32) for k, v in v_to_rows.items()}
        self.scenes_arr = scenes
        self.frame_ids_arr = fids
        self.pts_times_arr = pts
        self.all_image_paths = paths
        self.image_path_to_idx = path_to_i
        self.hash_index = h_idx

        # Load ASR metadata
        m = len(asr_rows)
        self.asr_texts = [str(r[1]) for r in asr_rows]
        self.asr_video_names = [str(r[2]) for r in asr_rows]
        self.asr_image_paths = [str(r[3]).replace("\\", "/") for r in asr_rows]
        self.asr_pts_times = np.asarray([float(r[4]) for r in asr_rows], dtype=np.float32)
        self.asr_frame_ids = np.asarray([int(r[5]) for r in asr_rows], dtype=np.int32)
        self.asr_image_path_to_idx = {p: i for i, p in enumerate(self.asr_image_paths) if p}

        # Load vector matrices (mmap_mode='r' keeps RAM footprint minimal on 12 GB CPU machines!)
        self.pe_matrix, self.pe_faiss = self._load_vector_slot("pe_core", expected_rows=n)
        self.sig_matrix, self.sig_faiss = self._load_vector_slot("siglip2", expected_rows=n)
        self.legacy_matrix, self.legacy_faiss = self._load_vector_slot("legacy_clip", expected_rows=n)
        if m > 0:
            self.asr_matrix, self.asr_faiss = self._load_vector_slot("asr", expected_rows=m)

        if faiss is not None:
            faiss.omp_set_num_threads(os.cpu_count() or 4)

        summary = self.status_summary()
        print(f"[DB] Loaded HybridSearchStore in {time.time() - t0:.2f}s: {json.dumps(summary, ensure_ascii=False)}")
        return summary

    def _load_vector_slot(self, prefix: str, expected_rows: int):
        npy_path = self.db_dir / f"{prefix}_fp16.npy"
        faiss_path = self.db_dir / f"{prefix}.faiss"
        mat = None
        f_idx = None
        if npy_path.is_file():
            mat = np.load(npy_path, mmap_mode="r", allow_pickle=False)
            if mat.shape[0] != expected_rows:
                raise ValueError(f"{npy_path} row count {mat.shape[0]} != metadata rows {expected_rows}")
        if faiss is not None and faiss_path.is_file():
            f_idx = faiss.read_index(str(faiss_path))
            if hasattr(f_idx, "nprobe"):
                f_idx.nprobe = 64
        return mat, f_idx

    def get_video_name(self, row_idx: int) -> str:
        return self.video_name_unique[int(self.video_name_idx_arr[row_idx])]

    def parse_video_filter(self, video_filter: str) -> Optional[np.ndarray]:
        if not video_filter or not video_filter.strip():
            return None
        prefixes = [p.strip().upper() for p in video_filter.split(",") if p.strip()]
        if not prefixes:
            return None
        matched = [
            idxs
            for v_name, idxs in self.video_to_indices.items()
            if any(v_name.upper().startswith(px) for px in prefixes)
        ]
        return np.concatenate(matched) if matched else np.zeros(0, dtype=np.int32)

    def search_fused_fast(
        self,
        q_pe: Optional[np.ndarray],
        q_sig: Optional[np.ndarray],
        q_legacy: Optional[np.ndarray] = None,
        *,
        subset_idxs: Optional[np.ndarray] = None,
        w_pe: float = 0.70,
        method: str = "minmax",
        beta: float = 1.0,
        kappa: float = 60.0,
        shortlist_L: int = 4096,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """FAISS-accelerated union-of-top-L shortlist fusion (~15ms on 177k-400k CPU vectors)."""
        if subset_idxs is not None or self.num_keyframes <= shortlist_L:
            sim_pe, sim_sig = self.compute_model_similarities(q_pe, q_sig, q_legacy, subset_idxs=subset_idxs)
            return fuse_scores(sim_pe, sim_sig, w_pe=w_pe, method=method, beta=beta, kappa=kappa), subset_idxs

        cand_sets: list[np.ndarray] = []
        cand_scores: list[tuple[str, np.ndarray]] = []
        L = min(shortlist_L, self.num_keyframes)
        m_norm = (method or "minmax").lower()
        need_pe = m_norm != "sig_only" and self.pe_faiss is not None and q_pe is not None
        need_sig = m_norm != "pe_only" and self.sig_faiss is not None and q_sig is not None
        if need_pe:
            sc, ids = self.pe_faiss.search(np.asarray(q_pe, dtype=np.float32).reshape(1, -1), L)
            mask = ids[0] >= 0
            cand_sets.append(ids[0][mask].astype(np.int32))
            cand_scores.append(("pe", sc[0][mask].astype(np.float32)))
        if need_sig:
            sc, ids = self.sig_faiss.search(np.asarray(q_sig, dtype=np.float32).reshape(1, -1), L)
            mask = ids[0] >= 0
            cand_sets.append(ids[0][mask].astype(np.int32))
            cand_scores.append(("sig", sc[0][mask].astype(np.float32)))
        if not cand_sets and self.legacy_faiss is not None and q_legacy is not None:
            sc, ids = self.legacy_faiss.search(np.asarray(q_legacy, dtype=np.float32).reshape(1, -1), L)
            mask = ids[0] >= 0
            cand_sets.append(ids[0][mask].astype(np.int32))
            cand_scores.append(("pe", sc[0][mask].astype(np.float32)))

        if not cand_sets:
            sim_pe, sim_sig = self.compute_model_similarities(q_pe, q_sig, q_legacy, subset_idxs=None)
            return fuse_scores(sim_pe, sim_sig, w_pe=w_pe, method=method, beta=beta, kappa=kappa), None

        if len(cand_sets) == 1:
            # Exact inner products already computed in RAM by FAISS — zero scattered mmap page faults
            slot_kind, slot_sc = cand_scores[0]
            sim_pe = slot_sc if slot_kind == "pe" else None
            sim_sig = slot_sc if slot_kind == "sig" else None
            fused = fuse_scores(sim_pe, sim_sig, w_pe=w_pe, method=method, beta=beta, kappa=kappa)
            return fused, cand_sets[0]

        cand_idxs = np.unique(np.concatenate(cand_sets))
        sim_pe, sim_sig = self.compute_model_similarities(q_pe, q_sig, q_legacy, subset_idxs=cand_idxs)
        fused = fuse_scores(sim_pe, sim_sig, w_pe=w_pe, method=method, beta=beta, kappa=kappa)
        return fused, cand_idxs

    def compute_model_similarities_batch(
        self,
        q_pe: Optional[np.ndarray],
        q_sig: Optional[np.ndarray],
        q_legacy: Optional[np.ndarray] = None,
        subset_idxs: Optional[np.ndarray] = None,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Batch [B, D] query similarity against subset_idxs (single mmap slice read across all events)."""
        sim_pe = self._dot_batch(self.pe_matrix, q_pe, subset_idxs)
        sim_sig = self._dot_batch(self.sig_matrix, q_sig, subset_idxs)
        if sim_pe is None and sim_sig is None and q_legacy is not None:
            sim_pe = self._dot_batch(self.legacy_matrix, q_legacy, subset_idxs)
        return sim_pe, sim_sig

    @staticmethod
    def _dot_batch(
        mat: Optional[np.ndarray],
        q_mat: Optional[np.ndarray],
        subset_idxs: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        if mat is None or q_mat is None or mat.shape[0] == 0:
            return None
        q = np.asarray(q_mat, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        if mat.shape[1] != q.shape[1]:
            return None
        if subset_idxs is not None:
            if subset_idxs.size == 0:
                return np.zeros((q.shape[0], 0), dtype=np.float32)
            sub = np.asarray(mat[subset_idxs], dtype=np.float32)
            return q @ sub.T
        n = mat.shape[0]
        out = np.empty((q.shape[0], n), dtype=np.float32)
        step = 32768
        for s in range(0, n, step):
            e = min(s + step, n)
            sub = np.asarray(mat[s:e], dtype=np.float32)
            out[:, s:e] = q @ sub.T
        return out

    def compute_model_similarities(
        self,
        q_pe: Optional[np.ndarray],
        q_sig: Optional[np.ndarray],
        q_legacy: Optional[np.ndarray] = None,
        subset_idxs: Optional[np.ndarray] = None,
    ) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Compute full or subset cosine similarity vectors for active vision-language models."""
        sim_pe = self._dot_one(self.pe_matrix, self.pe_faiss, q_pe, subset_idxs)
        sim_sig = self._dot_one(self.sig_matrix, self.sig_faiss, q_sig, subset_idxs)
        if sim_pe is None and sim_sig is None and q_legacy is not None:
            sim_pe = self._dot_one(self.legacy_matrix, self.legacy_faiss, q_legacy, subset_idxs)
        return sim_pe, sim_sig

    @staticmethod
    def _dot_one(
        mat: Optional[np.ndarray],
        f_idx: Any,
        q_vec: Optional[np.ndarray],
        subset_idxs: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        if mat is None or q_vec is None or mat.shape[0] == 0:
            return None
        q = np.asarray(q_vec, dtype=np.float32).reshape(-1)
        if mat.shape[1] != q.shape[0]:
            return None
        if subset_idxs is not None:
            if subset_idxs.size == 0:
                return np.zeros(0, dtype=np.float32)
            sub = np.asarray(mat[subset_idxs], dtype=np.float32)
            return sub @ q
        # Chunked fp16 -> fp32 matmul keeps peak transient RAM under ~120 MB even on 400k rows!
        n = mat.shape[0]
        out = np.empty(n, dtype=np.float32)
        step = 32768
        for s in range(0, n, step):
            e = min(s + step, n)
            out[s:e] = np.asarray(mat[s:e], dtype=np.float32) @ q
        return out

    # -----------------------------------------------------------------------
    # Full-Text BM25 Search for OCR & ASR (Elasticsearch -> MongoDB -> SQLite FTS5)
    # -----------------------------------------------------------------------
    def search_fulltext(
        self,
        kind: str,  # "ocr" | "asr"
        query: str,
        *,
        top_k: int = 200,
        video_filter: str = "",
    ) -> list[dict[str, Any]]:
        query = (query or "").strip()
        if not query:
            return []
        prefixes = [p.strip().upper() for p in video_filter.split(",") if p.strip()]
        q_fold = fold_vietnamese(query)

        # 1. Elasticsearch BM25
        if self.es_client is not None:
            es_idx = "aic_ocr" if kind == "ocr" else "aic_asr"
            try:
                if self.es_client.indices.exists(index=es_idx):
                    must = [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": ["text^2", "text_fold"],
                                "operator": "or",
                            }
                        }
                    ]
                    flt = (
                        {
                            "bool": {
                                "should": [{"prefix": {"video_name": px}} for px in prefixes],
                                "minimum_should_match": 1,
                            }
                        }
                        if prefixes
                        else None
                    )
                    body = {
                        "size": top_k,
                        "query": {"bool": {"must": must, **({"filter": flt} if flt else {})}},
                    }
                    resp = self.es_client.search(index=es_idx, body=body)
                    return [
                        {**h["_source"], "score": round(float(h["_score"]), 4)}
                        for h in resp["hits"]["hits"]
                    ]
            except Exception as exc:
                print(f"[WARN] ES {kind} search fallback to local store: {exc}")

        # 2. MongoDB $text search
        if self.mongo_db is not None:
            coll_name = "ocr_frames" if kind == "ocr" else "asr_segments"
            try:
                coll = self.mongo_db[coll_name]
                mongo_q: dict[str, Any] = {"$text": {"$search": f"{query} {q_fold}"}}
                if prefixes:
                    mongo_q["video_name"] = {"$regex": "^(" + "|".join(re.escape(px) for px in prefixes) + ")"}
                cursor = (
                    coll.find(mongo_q, {"_id": 0, "score": {"$meta": "textScore"}})
                    .sort([("score", {"$meta": "textScore"})])
                    .limit(top_k)
                )
                docs = list(cursor)
                if docs:
                    return docs
            except Exception as exc:
                print(f"[WARN] MongoDB {kind} search fallback to SQLite FTS5: {exc}")

        # 3. Embedded SQLite FTS5 BM25
        if not self.sqlite_path.is_file():
            return []
        tokens = [tok for tok in re.split(r"\W+", q_fold) if len(tok) >= 1]
        if not tokens:
            return []
        fts_expr = " OR ".join(f'"{t}"' for t in tokens[:24])
        if kind == "ocr":
            sql = (
                "SELECT o.image_path, o.video_name, o.frame_id, o.pts_time, o.text, -bm25(ocr_fts) AS sc "
                "FROM ocr_fts JOIN ocr_frames o ON o.ocr_id = ocr_fts.rowid "
                "WHERE ocr_fts MATCH ?"
            )
        else:
            sql = (
                "SELECT a.image_path, a.video_name, a.frame_id, a.pts_time, a.text, -bm25(asr_fts) AS sc "
                "FROM asr_fts JOIN asr_segments a ON a.seg_id = asr_fts.rowid "
                "WHERE asr_fts MATCH ?"
            )
        params: list[Any] = [fts_expr]
        if prefixes:
            col_v = "o.video_name" if kind == "ocr" else "a.video_name"
            sql += " AND (" + " OR ".join(f"upper({col_v}) LIKE ?" for _ in prefixes) + ")"
            params.extend(f"{px}%" for px in prefixes)
        sql += " ORDER BY sc DESC LIMIT ?"
        params.append(top_k)

        with sqlite3.connect(self.sqlite_path) as con:
            rows = con.execute(sql, params).fetchall()
        return [
            {
                "image_path": str(r[0]).replace("\\", "/"),
                "video_name": str(r[1]),
                "frame_id": int(r[2]),
                "pts_time": float(r[3]),
                "text": str(r[4]),
                "score": round(float(r[5]), 4),
            }
            for r in rows
        ]

    def status_summary(self) -> dict[str, Any]:
        return {
            "doc_backend": self.active_doc_backend,
            "db_dir": str(self.db_dir),
            "keyframes": self.num_keyframes,
            "videos": len(self.video_to_indices),
            "hashes": len(self.hash_index),
            "pe_core_loaded": self.pe_matrix is not None,
            "pe_core_dim": int(self.pe_matrix.shape[1]) if self.pe_matrix is not None else 0,
            "siglip2_loaded": self.sig_matrix is not None,
            "siglip2_dim": int(self.sig_matrix.shape[1]) if self.sig_matrix is not None else 0,
            "legacy_clip_loaded": self.legacy_matrix is not None,
            "asr_segments": len(self.asr_texts),
            "faiss_enabled": faiss is not None,
        }
