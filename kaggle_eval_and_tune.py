"""Self-contained Kaggle GPU script: KIS & TRAKE evaluation, hyperparameter tuning (train-only), and hold-out test benchmark.

Zero local setup required on Kaggle (GPU T4 x2 or P100, Internet ON):
  Cell 1:
    !pip install -q ijson omegaconf open_clip_torch
    !pip install -q --no-deps git+https://github.com/facebookresearch/perception_models.git
    !git clone -q https://github.com/ThienHuu09/AIC2027.git

  Cell 2:
    !python AIC2027/kaggle_eval_and_tune.py

Features:
- Auto-discovers `embeddings_pe_core*.json` (1024-d) and `embeddings_siglip2*.json` (768-d) anywhere under `/kaggle/input`
  (or pass `--pe-json` / `--sig-json` explicitly; supports multiple files for Batch 1 + Batch 2 union!).
- Reuses pre-cached Vietnamese->English translations (`testcase/translation_cache_vi_en.json`) so NO Gemini API key is needed
  (optional `GEMINI_API_KEY` env / Kaggle Secret if new Vietnamese queries are added).
- Runs query encoding + corpus matrix multiplications directly on CUDA GPU (`fp16` VRAM, ~620 MB for 177k frames -> <0.1s per matmul!).
- Strictly tunes all parameters on `data_train` ONLY (with 5-fold video-grouped CV), then runs ONCE on `data_test`.
- Writes `/kaggle/working/eval_output/{final_benchmark_report.json, selected_search.json, tuning_history.csv, train_error_analysis.json}`
  and `/kaggle/working/eval_results.zip` for 1-click download.
"""

from __future__ import annotations

import argparse
import ast
import csv
import gc
import hashlib
import json
import os
import re
import time
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Iterator, Optional

import ijson
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
VI_CHAR_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
_SCENE_STEM_RE = re.compile(r"(\d+)$")
_VIDEO_EXT_RE = re.compile(r"\.(mp4|avi|mkv|mov|webm)$", re.IGNORECASE)


# ===========================================================================
# 1. SELF-CONTAINED FUSION & VECTORIZED EXACT TRAKE DP (Zero external imports)
# ===========================================================================
def canonical_video_name(raw: str) -> str:
    return _VIDEO_EXT_RE.sub("", (raw or "").strip())


def extract_scene_number(image_path: str, fallback: int = 0) -> int:
    stem = Path(str(image_path).replace("\\", "/")).stem
    m = _SCENE_STEM_RE.search(stem)
    return int(m.group(1)) if m else int(fallback)


def is_vietnamese(text: str) -> bool:
    return bool(text and VI_CHAR_RE.search(text))


def _minmax_norm(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores.astype(np.float32)
    s_min = float(np.min(scores))
    s_max = float(np.max(scores))
    if s_max - s_min < 1e-8:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - s_min) / (s_max - s_min)).astype(np.float32)


def _zscore_norm(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores.astype(np.float32)
    mean = float(np.mean(scores))
    std = float(np.std(scores))
    if std < 1e-8:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - mean) / std).astype(np.float32)


def _rrf_scores(scores: np.ndarray, kappa: float = 60.0) -> np.ndarray:
    n = scores.shape[0]
    if n == 0:
        return scores.astype(np.float32)
    order = np.argsort(-scores)
    ranks = np.empty(n, dtype=np.float32)
    ranks[order] = np.arange(1, n + 1, dtype=np.float32)
    return (1.0 / (kappa + ranks)).astype(np.float32)


def fuse_scores(
    sim_pe: Optional[np.ndarray],
    sim_sig: Optional[np.ndarray],
    *,
    w_pe: float = 0.70,
    method: str = "minmax",
    beta: float = 0.30,
    kappa: float = 60.0,
) -> np.ndarray:
    method = (method or "minmax").lower()
    if sim_pe is None and sim_sig is None:
        return np.zeros(0, dtype=np.float32)
    if sim_sig is None or method == "pe_only":
        assert sim_pe is not None
        return np.asarray(sim_pe, dtype=np.float32)
    if sim_pe is None or method == "sig_only":
        assert sim_sig is not None
        return np.asarray(sim_sig, dtype=np.float32)

    pe_arr = np.asarray(sim_pe, dtype=np.float32)
    sig_arr = np.asarray(sim_sig, dtype=np.float32)
    w_pe = float(max(0.0, min(1.0, w_pe)))
    w_sig = 1.0 - w_pe

    if method == "zscore":
        return w_pe * _zscore_norm(pe_arr) + w_sig * _zscore_norm(sig_arr)
    if method == "rrf":
        return (w_pe * _rrf_scores(pe_arr, kappa) + w_sig * _rrf_scores(sig_arr, kappa)) * kappa
    if method == "hybrid":
        mm = w_pe * _minmax_norm(pe_arr) + w_sig * _minmax_norm(sig_arr)
        rrf = (w_pe * _rrf_scores(pe_arr, kappa) + w_sig * _rrf_scores(sig_arr, kappa)) * kappa
        return (1.0 - beta) * mm + beta * _minmax_norm(rrf)
    return w_pe * _minmax_norm(pe_arr) + w_sig * _minmax_norm(sig_arr)


def solve_trake_sequences_dp(
    video_candidates: dict[str, dict[int, list[tuple[float, float, int, int]]]],
    num_events: int,
    *,
    top_k: int = 50,
    max_span: float = 300.0,
    lambda_span: float = 0.003,
    agg: str = "mean",
    max_seq_per_video: int = 1,
) -> list[dict[str, Any]]:
    """Vectorized Exact DP solver across candidate videos. Each item: (pts_time, score, frame_id, scene_int)."""
    if num_events <= 0 or not video_candidates:
        return []
    use_min_agg = (agg or "mean").lower() == "min"
    inv_m = 1.0 / float(num_events)
    all_sequences: list[dict[str, Any]] = []

    for video_name, ev_map in video_candidates.items():
        if any(e not in ev_map or not ev_map[e] for e in range(num_events)):
            continue
        event_lists = [sorted(ev_map[e], key=lambda x: (x[0], x[2])) for e in range(num_events)]

        if num_events == 1:
            ranked_1 = sorted(event_lists[0], key=lambda x: x[1], reverse=True)[:max_seq_per_video]
            for pts, sc, fid, sc_num in ranked_1:
                all_sequences.append({"video_name": video_name, "total_score": float(sc), "scenes": [sc_num]})
            continue

        first_list = event_lists[0]
        s_len = len(first_list)
        first_pts = np.asarray([it[0] for it in first_list], dtype=np.float64)
        first_sc = np.asarray([it[1] for it in first_list], dtype=np.float64)

        if not use_min_agg:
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

                cur_dp = np.where(
                    valid, picked_val - lambda_span * cur_pts[None, :] + cur_sc_arr[None, :] * inv_m, -np.inf
                )
                cur_pr = np.where(valid, picked_idx, -1).astype(np.int32)
                dp_scores_np.append(cur_dp)
                dp_prevs_np.append(cur_pr)
                prev_pts = cur_pts

            last_dp = dp_scores_np[-1]
            valid_s, valid_end = np.where(last_dp > -np.inf)
            if valid_s.size > 0:
                end_vals = last_dp[valid_s, valid_end]
                order = np.argsort(-end_vals)
                used_fids: set[int] = set()
                accepted = 0
                for ord_i in order:
                    if accepted >= max_seq_per_video:
                        break
                    s_i = int(valid_s[ord_i])
                    curr = int(valid_end[ord_i])
                    chosen_rev = []
                    for e in range(num_events - 1, -1, -1):
                        chosen_rev.append(event_lists[e][curr])
                        curr = int(dp_prevs_np[e][s_i, curr])
                    fids_cand = {it[2] for it in chosen_rev}
                    if fids_cand & used_fids:
                        continue
                    used_fids |= fids_cand
                    accepted += 1
                    chosen_rev.reverse()
                    all_sequences.append(
                        {
                            "video_name": video_name,
                            "total_score": float(end_vals[ord_i]),
                            "scenes": [it[3] for it in chosen_rev],
                        }
                    )
        else:
            # Vectorized MinMax bottleneck DP: maximize min_e(score_e) - lambda_span * (t_last - t_0)
            dp0 = np.full((s_len, s_len), -np.inf, dtype=np.float64)
            np.fill_diagonal(dp0, first_sc)
            dp_scores_np = [dp0]
            dp_prevs_np = [np.full((s_len, s_len), -1, dtype=np.int32)]
            prev_pts = first_pts
            for e in range(1, num_events):
                cur_list = event_lists[e]
                k_prev = prev_pts.shape[0]
                cur_pts = np.asarray([it[0] for it in cur_list], dtype=np.float64)
                cur_sc_arr = np.asarray([it[1] for it in cur_list], dtype=np.float64)

                prev_dp = dp_scores_np[e - 1]
                pref_val = np.maximum.accumulate(prev_dp, axis=1)
                is_new_max = np.zeros((s_len, k_prev), dtype=bool)
                is_new_max[:, 0] = prev_dp[:, 0] > -np.inf
                if k_prev > 1:
                    is_new_max[:, 1:] = prev_dp[:, 1:] > pref_val[:, :-1]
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
                cur_dp = np.where(valid, np.minimum(picked_val, cur_sc_arr[None, :]), -np.inf)
                cur_pr = np.where(valid, picked_idx, -1).astype(np.int32)
                dp_scores_np.append(cur_dp)
                dp_prevs_np.append(cur_pr)
                prev_pts = cur_pts

            last_pts = np.asarray([it[0] for it in event_lists[-1]], dtype=np.float64)
            last_dp = np.where(
                dp_scores_np[-1] > -np.inf,
                dp_scores_np[-1] - lambda_span * (last_pts[None, :] - first_pts[:, None]),
                -np.inf,
            )
            valid_s, valid_end = np.where(last_dp > -np.inf)
            if valid_s.size > 0:
                end_vals = last_dp[valid_s, valid_end]
                order = np.argsort(-end_vals)
                used_fids = set()
                accepted = 0
                for ord_i in order:
                    if accepted >= max_seq_per_video:
                        break
                    s_i = int(valid_s[ord_i])
                    curr = int(valid_end[ord_i])
                    chosen_rev = []
                    for e in range(num_events - 1, -1, -1):
                        chosen_rev.append(event_lists[e][curr])
                        curr = int(dp_prevs_np[e][s_i, curr])
                    fids_cand = {it[2] for it in chosen_rev}
                    if fids_cand & used_fids:
                        continue
                    used_fids |= fids_cand
                    accepted += 1
                    chosen_rev.reverse()
                    all_sequences.append(
                        {
                            "video_name": video_name,
                            "total_score": float(end_vals[ord_i]),
                            "scenes": [it[3] for it in chosen_rev],
                        }
                    )

    all_sequences.sort(key=lambda x: x["total_score"], reverse=True)
    return all_sequences[:top_k]


# ===========================================================================
# 2. AUTO-DISCOVER KAGGLE EMBEDDINGS & STREAM INTO GPU / FP16 ARRAYS
# ===========================================================================
def auto_discover_embedding_jsons(search_roots: list[Path]) -> tuple[list[Path], list[Path]]:
    pe_files: list[Path] = []
    sig_files: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.json")):
            name_l = p.name.lower()
            if "pe_core" in name_l or "pecore" in name_l or name_l == "embeddings_pe.json":
                if p.stat().st_size > 10_000_000:
                    pe_files.append(p)
            elif "siglip" in name_l:
                if p.stat().st_size > 10_000_000:
                    sig_files.append(p)
    return pe_files, sig_files


def stream_json_items(paths: list[Path]) -> Iterator[dict[str, Any]]:
    for p in paths:
        with p.open("rb") as f:
            for item in ijson.items(f, "item", use_float=True):
                yield item


class CorpusMemoryStore:
    def __init__(
        self,
        pe_matrix_fp16: np.ndarray,
        sig_matrix_fp16: np.ndarray,
        video_name_unique: list[str],
        video_name_idx_arr: np.ndarray,
        video_to_indices: dict[str, np.ndarray],
        scenes_arr: np.ndarray,
        frame_ids_arr: np.ndarray,
        pts_times_arr: np.ndarray,
    ) -> None:
        self.pe_matrix = pe_matrix_fp16
        self.sig_matrix = sig_matrix_fp16
        self.num_keyframes = int(pe_matrix_fp16.shape[0])
        self.video_name_unique = video_name_unique
        self.video_name_idx_arr = video_name_idx_arr
        self.video_to_indices = video_to_indices
        self.scenes_arr = scenes_arr
        self.frame_ids_arr = frame_ids_arr
        self.pts_times_arr = pts_times_arr

    def get_video_name(self, idx: int) -> str:
        return self.video_name_unique[int(self.video_name_idx_arr[idx])]


def load_corpus_from_jsons_or_cache(
    pe_paths: list[Path],
    sig_paths: list[Path],
    cache_dir: Path,
) -> CorpusMemoryStore:
    cache_meta = cache_dir / "corpus_meta.npz"
    pe_npy = cache_dir / "pe_core_fp16.npy"
    sig_npy = cache_dir / "siglip2_fp16.npy"

    if cache_meta.is_file() and pe_npy.is_file() and sig_npy.is_file():
        print(f"[CORPUS] Loading pre-parsed fp16 corpus cache from {cache_dir} ...")
        pe_mat = np.load(pe_npy, mmap_mode="r")
        sig_mat = np.load(sig_npy, mmap_mode="r")
        meta = np.load(cache_meta, allow_pickle=True)
        v_unique = [str(x) for x in meta["video_name_unique"].tolist()]
        v_idx_arr = meta["video_name_idx_arr"].astype(np.int32)
        v_to_rows: dict[str, list[int]] = {}
        for idx_i, vid_i in enumerate(v_idx_arr.tolist()):
            v_to_rows.setdefault(v_unique[vid_i], []).append(idx_i)
        return CorpusMemoryStore(
            pe_mat,
            sig_mat,
            v_unique,
            v_idx_arr,
            {k: np.asarray(v, dtype=np.int32) for k, v in v_to_rows.items()},
            meta["scenes_arr"].astype(np.int32),
            meta["frame_ids_arr"].astype(np.int32),
            meta["pts_times_arr"].astype(np.float32),
        )

    t0 = time.time()
    print(f"[CORPUS] Streaming PE-Core ({[p.name for p in pe_paths]}) + SigLIP2 ({[p.name for p in sig_paths]}) ...")
    seen: set[tuple[str, int]] = set()
    n_unique = 0
    d_pe = 0
    for row in stream_json_items(pe_paths):
        if d_pe == 0:
            d_pe = len(row["embedding"])
        key = (canonical_video_name(row["video_name"]), extract_scene_number(row["image_path"]))
        if key not in seen:
            seen.add(key)
            n_unique += 1

    first_sig = next(stream_json_items(sig_paths))
    d_sig = len(first_sig["embedding"])
    print(f"[CORPUS] Found {n_unique:,} unique keyframes (PE dim={d_pe}, SigLIP2 dim={d_sig}) in {time.time() - t0:.1f}s")

    cache_dir.mkdir(parents=True, exist_ok=True)
    pe_mm = np.lib.format.open_memmap(pe_npy, mode="w+", dtype=np.float16, shape=(n_unique, d_pe))
    sig_mm = np.lib.format.open_memmap(sig_npy, mode="w+", dtype=np.float16, shape=(n_unique, d_sig))

    v_unique: list[str] = []
    v_to_id: dict[str, int] = {}
    v_idx_arr = np.zeros(n_unique, dtype=np.int32)
    v_to_rows = {}
    scenes = np.zeros(n_unique, dtype=np.int32)
    fids = np.zeros(n_unique, dtype=np.int32)
    pts = np.zeros(n_unique, dtype=np.float32)

    seen.clear()
    w_i = 0
    for pe_row, sig_row in zip(stream_json_items(pe_paths), stream_json_items(sig_paths)):
        vid = canonical_video_name(pe_row["video_name"])
        sc = extract_scene_number(pe_row["image_path"])
        vid_s = canonical_video_name(sig_row["video_name"])
        sc_s = extract_scene_number(sig_row["image_path"])
        if (vid, sc) != (vid_s, sc_s):
            raise AssertionError(f"Row mismatch at {w_i}: PE={(vid, sc)} vs SigLIP2={(vid_s, sc_s)}")
        if (vid, sc) in seen:
            continue
        seen.add((vid, sc))

        vp = np.asarray(pe_row["embedding"], dtype=np.float32)
        vs = np.asarray(sig_row["embedding"], dtype=np.float32)
        vp /= max(float(np.linalg.norm(vp)), 1e-12)
        vs /= max(float(np.linalg.norm(vs)), 1e-12)
        pe_mm[w_i] = vp.astype(np.float16)
        sig_mm[w_i] = vs.astype(np.float16)

        if vid not in v_to_id:
            v_to_id[vid] = len(v_unique)
            v_unique.append(vid)
        vid_int = v_to_id[vid]
        v_idx_arr[w_i] = vid_int
        v_to_rows.setdefault(vid, []).append(w_i)
        scenes[w_i] = sc
        fids[w_i] = int(pe_row["frame_id"])
        pts[w_i] = float(pe_row["pts_time"])
        w_i += 1
        if w_i % 50000 == 0:
            print(f"  [CORPUS] Loaded {w_i:,}/{n_unique:,} vectors ({time.time() - t0:.1f}s)")

    pe_mm.flush()
    sig_mm.flush()
    np.savez(
        cache_meta,
        video_name_unique=np.asarray(v_unique, dtype=object),
        video_name_idx_arr=v_idx_arr,
        scenes_arr=scenes,
        frame_ids_arr=fids,
        pts_times_arr=pts,
    )
    print(f"[CORPUS] Ready: {n_unique:,} keyframes across {len(v_unique)} videos ({time.time() - t0:.1f}s)")
    return CorpusMemoryStore(
        pe_mm,
        sig_mm,
        v_unique,
        v_idx_arr,
        {k: np.asarray(v, dtype=np.int32) for k, v in v_to_rows.items()},
        scenes,
        fids,
        pts,
    )


# ===========================================================================
# 3. TESTCASE LOADING, CACHED VI->EN TRANSLATION & GPU QUERY ENCODING
# ===========================================================================
def parse_int_list(val: str) -> list[int]:
    val = (val or "").strip()
    if not val:
        return []
    try:
        parsed = ast.literal_eval(val)
        if isinstance(parsed, (list, tuple)):
            return [int(x) for x in parsed]
        if isinstance(parsed, int):
            return [int(parsed)]
    except Exception:
        pass
    return [int(m) for m in re.findall(r"\d+", val)]


def split_clauses(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+|\n+|;\s+", text) if p and len(p.strip()) >= 8]
    return parts[:6] if len(parts) >= 2 else [text]


def load_kis_csv(path: Path, tag: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not path.is_file():
        return items
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            q = (row.get("query") or "").strip()
            vid = (row.get("video") or "").strip()
            if not q or not vid:
                continue
            sc = int(row.get("scene") or 0)
            ans = parse_int_list(row.get("answer_scenes") or "") or [sc]
            exact = parse_int_list(row.get("exact_scenes") or "") or [sc]
            segs = [(row.get(f"seg_{i}") or "").strip() for i in range(1, 5)]
            segs = [s for s in segs if s]
            clauses = segs if len(segs) >= 2 else split_clauses(q)
            items.append(
                {
                    "qid": f"{tag}_{row.get('source_id') or idx}",
                    "tag": tag,
                    "video": vid,
                    "scene": sc,
                    "answer_scenes": ans,
                    "exact_scenes": exact,
                    "query": q,
                    "clauses": clauses,
                }
            )
    return items


def load_trake_csv(path: Path, tag: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    if not path.is_file():
        return items
    with path.open("r", encoding="utf-8-sig", errors="replace") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            vid = (row.get("video") or "").strip()
            if not vid:
                continue
            events: list[str] = []
            ans_list: list[list[int]] = []
            exact_list: list[list[int]] = []
            for e_i in range(1, 5):
                ev_txt = (row.get(f"event_{e_i}") or "").strip()
                sc_raw = (row.get(f"scene_{e_i}") or "").strip()
                if not ev_txt:
                    continue
                sc_val = int(sc_raw) if sc_raw.isdigit() else 0
                ans = parse_int_list(row.get(f"answer_scenes_{e_i}") or "") or ([sc_val] if sc_val else [])
                ex = parse_int_list(row.get(f"exact_scenes_{e_i}") or "") or ([sc_val] if sc_val else ans)
                events.append(ev_txt)
                ans_list.append(ans)
                exact_list.append(ex)
            if not events:
                continue
            items.append(
                {
                    "qid": f"{tag}_{row.get('source_id') or idx}",
                    "tag": tag,
                    "video": vid,
                    "query": (row.get("query") or "").strip(),
                    "context_query": (row.get("context_query") or "").strip(),
                    "events": events,
                    "answer_scenes": ans_list,
                    "exact_scenes": exact_list,
                }
            )
    return items


def load_or_translate_vi(vi_texts: list[str], cache_paths: list[Path], out_cache: Path) -> dict[str, str]:
    cache: dict[str, str] = {}
    for cp in cache_paths:
        if cp.is_file():
            cache.update(json.loads(cp.read_text(encoding="utf-8")))

    missing = [t for t in vi_texts if t and t not in cache]
    if not missing:
        print(f"[TRANSLATE] 100% cache hit for all {len(vi_texts)} strings (0 API calls needed).")
        return cache

    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        try:
            from kaggle_secrets import UserSecretsClient  # type: ignore

            api_key = (UserSecretsClient().get_secret("GEMINI_API_KEY") or "").strip()
        except Exception:
            api_key = ""

    if not api_key:
        print(f"[WARN] {len(missing)} new VI strings without GEMINI_API_KEY; keeping original text.")
        for t in missing:
            cache[t] = t
        return cache

    from google import genai
    from google.genai import types as genai_types

    client = genai.Client(api_key=api_key)
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
    for s in range(0, len(missing), 12):
        chunk = missing[s : s + 12]
        numbered = "\n".join(f"{i+1}. {txt}" for i, txt in enumerate(chunk))
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=(
                    "Translate each numbered Vietnamese visual-retrieval query into concise English (<60 words each), "
                    "preserving every visual object, color, count, outfit, action, and text clue. "
                    f"Return ONLY a JSON array of {len(chunk)} strings:\n\n{numbered}"
                ),
                config=genai_types.GenerateContentConfig(temperature=0.0, response_mime_type="application/json"),
            )
            arr = json.loads(resp.text)
            for src, dst in zip(chunk, arr):
                cache[src] = str(dst).strip() or src
        except Exception as exc:
            print(f"[WARN] Gemini translate batch skipped ({exc})")
            for src in chunk:
                cache[src] = src
        time.sleep(2.0)

    out_cache.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    return cache


def encode_queries_gpu_or_cpu(unique_texts: list[str], out_dir: Path, device: str) -> tuple[np.ndarray, np.ndarray]:
    pe_path = out_dir / "query_vecs_pe.npy"
    sig_path = out_dir / "query_vecs_sig.npy"
    idx_path = out_dir / "text_index.json"

    if idx_path.is_file() and pe_path.is_file() and sig_path.is_file():
        if json.loads(idx_path.read_text(encoding="utf-8")) == unique_texts:
            print(f"[ENCODE] Reusing cached {len(unique_texts)} query embeddings from {out_dir}")
            return np.load(pe_path), np.load(sig_path)

    idx_path.write_text(json.dumps(unique_texts, ensure_ascii=False, indent=2), encoding="utf-8")

    # 1. PE-Core-B16-224
    import core.vision_encoder.pe as pe
    import core.vision_encoder.transforms as pe_transforms

    t0 = time.time()
    pe_cfg = os.environ.get("PE_MODEL_CONFIG", "PE-Core-B16-224")
    print(f"[ENCODE] Loading {pe_cfg} on {device} for {len(unique_texts)} strings...")
    model_pe = pe.CLIP.from_config(pe_cfg, pretrained=True).to(device).eval()
    tok_pe = pe_transforms.get_text_tokenizer(model_pe.context_length)
    pe_vecs = np.zeros((len(unique_texts), 1024), dtype=np.float16)
    bs = 256 if device.startswith("cuda") else 64
    with torch.inference_mode():
        for s in range(0, len(unique_texts), bs):
            toks = tok_pe(unique_texts[s : s + bs]).to(device)
            feats = model_pe.encode_text(toks).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            pe_vecs[s : s + bs] = feats.cpu().numpy().astype(np.float16)
    np.save(pe_path, pe_vecs)
    del model_pe, tok_pe
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()
    print(f"[ENCODE] PE-Core finished in {time.time() - t0:.1f}s")

    # 2. SigLIP2-B16-224
    from transformers import AutoModel, AutoProcessor

    t1 = time.time()
    sig_name = os.environ.get("SIGLIP_MODEL_NAME", "google/siglip2-base-patch16-224")
    print(f"[ENCODE] Loading {sig_name} on {device}...")
    proc_sig = AutoProcessor.from_pretrained(sig_name)
    model_sig = AutoModel.from_pretrained(sig_name).to(device).eval()
    sig_vecs = np.zeros((len(unique_texts), 768), dtype=np.float16)
    with torch.inference_mode():
        for s in range(0, len(unique_texts), bs):
            batch = [t.lower() for t in unique_texts[s : s + bs]]
            inputs = proc_sig(text=batch, padding="max_length", max_length=64, truncation=True, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            raw = model_sig.get_text_features(**inputs)
            feats = (
                raw
                if isinstance(raw, torch.Tensor)
                else (raw.pooler_output if getattr(raw, "pooler_output", None) is not None else raw.last_hidden_state[:, 0])
            ).float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            sig_vecs[s : s + bs] = feats.cpu().numpy().astype(np.float16)
    np.save(sig_path, sig_vecs)
    del model_sig, proc_sig
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    gc.collect()
    print(f"[ENCODE] SigLIP2 finished in {time.time() - t1:.1f}s")
    return pe_vecs, sig_vecs


# ===========================================================================
# 4. CUDA-ACCELERATED SIMILARITY SHORTLIST CACHES & TUNING SWEEPS
# ===========================================================================
def fast_matmul(q_fp16: np.ndarray, corpus_fp16: np.ndarray, device: str) -> np.ndarray:
    """Compute [Q, N] float32 inner products using CUDA Tensor Cores when available (<0.1s on T4!)."""
    if device.startswith("cuda") and q_fp16.shape[0] > 0:
        with torch.inference_mode():
            q_gpu = torch.as_tensor(np.ascontiguousarray(q_fp16), dtype=torch.float16, device=device)
            n = corpus_fp16.shape[0]
            out = np.empty((q_fp16.shape[0], n), dtype=np.float32)
            # Stream corpus in 65,536-row chunks (~128 MB VRAM) so even 500k frames fit easily on any GPU
            step = 65536
            for s in range(0, n, step):
                e = min(s + step, n)
                c_gpu = torch.as_tensor(np.ascontiguousarray(corpus_fp16[s:e]), dtype=torch.float16, device=device)
                prod = torch.matmul(q_gpu, c_gpu.T).float()
                out[:, s:e] = prod.cpu().numpy()
                del c_gpu, prod
            del q_gpu
            torch.cuda.empty_cache()
            return out

    q32 = np.ascontiguousarray(q_fp16, dtype=np.float32)
    n = corpus_fp16.shape[0]
    out = np.empty((q32.shape[0], n), dtype=np.float32)
    for s in range(0, n, 16384):
        e = min(s + 16384, n)
        out[:, s:e] = q32 @ np.asarray(corpus_fp16[s:e], dtype=np.float32).T
    return out


def video_fold(video_name: str, k_folds: int = 5) -> int:
    return int(hashlib.md5(video_name.encode("utf-8")).hexdigest()[:8], 16) % k_folds


def build_neighbor_arrays(store: CorpusMemoryStore) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = store.num_keyframes
    prev_idx = np.arange(n, dtype=np.int32)
    next_idx = np.arange(n, dtype=np.int32)
    dt_prev = np.full(n, 1e9, dtype=np.float32)
    dt_next = np.full(n, 1e9, dtype=np.float32)
    for idxs in store.video_to_indices.values():
        if idxs.size <= 1:
            continue
        ord_i = idxs[np.argsort(store.scenes_arr[idxs])]
        pts = store.pts_times_arr[ord_i]
        prev_idx[ord_i[1:]] = ord_i[:-1]
        next_idx[ord_i[:-1]] = ord_i[1:]
        dt_prev[ord_i[1:]] = np.abs(pts[1:] - pts[:-1])
        dt_next[ord_i[:-1]] = np.abs(pts[1:] - pts[:-1])
    return prev_idx, next_idx, dt_prev, dt_next


def build_kis_cache(
    items: list[dict[str, Any]],
    pe_vecs: np.ndarray,
    sig_vecs: np.ndarray,
    store: CorpusMemoryStore,
    prev_idx: np.ndarray,
    next_idx: np.ndarray,
    dt_prev: np.ndarray,
    dt_next: np.ndarray,
    device: str,
    shortlist_L: int = 1024,
) -> list[dict[str, Any]]:
    if not items:
        return []
    t0 = time.time()
    q_ids = [it["q_vec_id"] for it in items]
    sim_pe_all = fast_matmul(pe_vecs[q_ids], store.pe_matrix, device)
    sim_sig_all = fast_matmul(sig_vecs[q_ids], store.sig_matrix, device)

    multi_vids: list[int] = []
    vid_map: dict[int, int] = {}
    for it in items:
        if len(it.get("clause_vec_ids", [])) >= 2:
            for cid in it["clause_vec_ids"]:
                if cid >= 0 and cid not in vid_map:
                    vid_map[cid] = len(multi_vids)
                    multi_vids.append(cid)
        for cum_id in it.get("cum_vec_ids", []):
            if cum_id >= 0 and cum_id not in vid_map:
                vid_map[cum_id] = len(multi_vids)
                multi_vids.append(cum_id)

    clause_pe_mat = fast_matmul(pe_vecs[multi_vids], store.pe_matrix, device) if multi_vids else None
    clause_sig_mat = fast_matmul(sig_vecs[multi_vids], store.sig_matrix, device) if multi_vids else None

    cache: list[dict[str, Any]] = []
    for qi, it in enumerate(items):
        sp = sim_pe_all[qi]
        ss = sim_sig_all[qi]
        L = min(shortlist_L, sp.shape[0])
        top_pe = np.argpartition(-sp, L - 1)[:L]
        top_sig = np.argpartition(-ss, L - 1)[:L]
        cands = np.unique(np.concatenate([top_pe, top_sig])).astype(np.int32)
        p_idx = prev_idx[cands]
        n_idx = next_idx[cands]

        entry: dict[str, Any] = {
            "qid": it["qid"],
            "tag": it["tag"],
            "query": it["query"],
            "q_en": it["q_en"],
            "video": it["video"],
            "fold": video_fold(it["video"]),
            "ans_set": set(it["answer_scenes"]),
            "exact_set": set(it["exact_scenes"]),
            "cand_vids": [store.get_video_name(int(c)) for c in cands],
            "cand_scenes": store.scenes_arr[cands],
            "pe": sp[cands],
            "sig": ss[cands],
            "pe_prev": sp[p_idx],
            "pe_next": sp[n_idx],
            "sig_prev": ss[p_idx],
            "sig_next": ss[n_idx],
            "dt_prev": dt_prev[cands],
            "dt_next": dt_next[cands],
            "clauses_pe": [],
            "clauses_sig": [],
            "clauses_win_pe": [],
            "clauses_win_sig": [],
            "cum_pe": [],
            "cum_sig": [],
        }

        c_ids = [cid for cid in it.get("clause_vec_ids", []) if cid >= 0]
        if len(c_ids) >= 2 and clause_pe_mat is not None and clause_sig_mat is not None:
            for cid in c_ids:
                mi = vid_map[cid]
                cpe_full = clause_pe_mat[mi]
                csig_full = clause_sig_mat[mi]
                entry["clauses_pe"].append(cpe_full[cands])
                entry["clauses_sig"].append(csig_full[cands])
                win_pe = cpe_full[cands].copy()
                win_sig = csig_full[cands].copy()
                for ci_pos, gi in enumerate(cands):
                    vn = entry["cand_vids"][ci_pos]
                    v_rows = store.video_to_indices[vn]
                    t_center = float(store.pts_times_arr[int(gi)])
                    w_rows = v_rows[np.abs(store.pts_times_arr[v_rows] - t_center) <= 12.0]
                    if w_rows.size > 0:
                        win_pe[ci_pos] = float(np.max(cpe_full[w_rows]))
                        win_sig[ci_pos] = float(np.max(csig_full[w_rows]))
                entry["clauses_win_pe"].append(win_pe)
                entry["clauses_win_sig"].append(win_sig)

        for cum_id in it.get("cum_vec_ids", []):
            if cum_id >= 0 and clause_pe_mat is not None and clause_sig_mat is not None:
                mi = vid_map[cum_id]
                entry["cum_pe"].append(clause_pe_mat[mi][cands])
                entry["cum_sig"].append(clause_sig_mat[mi][cands])

        cache.append(entry)

    del sim_pe_all, sim_sig_all, clause_pe_mat, clause_sig_mat
    print(f"[KIS CACHE] Precomputed {len(cache)} queries in {time.time() - t0:.1f}s")
    return cache


def eval_kis_config(
    cache: list[dict[str, Any]],
    *,
    method: str = "minmax",
    w_pe: float = 0.70,
    beta: float = 0.30,
    kappa: float = 60.0,
    temp_eta: float = 0.0,
    temp_max_dt: float = 6.0,
    clause_alpha: float = 0.0,
    clause_win_gamma: float = 0.0,
    fold_filter: Optional[int] = None,
    return_details: bool = False,
) -> dict[str, Any]:
    ranks_tol: list[int] = []
    ranks_ex: list[int] = []
    details: list[dict[str, Any]] = []

    for e in cache:
        if fold_filter is not None and e["fold"] != fold_filter:
            continue

        base = fuse_scores(e["pe"], e["sig"], w_pe=w_pe, method=method, beta=beta, kappa=kappa)
        if temp_eta > 0.0:
            f_prev = fuse_scores(e["pe_prev"], e["sig_prev"], w_pe=w_pe, method=method, beta=beta, kappa=kappa)
            f_next = fuse_scores(e["pe_next"], e["sig_next"], w_pe=w_pe, method=method, beta=beta, kappa=kappa)
            w_p = np.where(e["dt_prev"] <= temp_max_dt, f_prev, base)
            w_n = np.where(e["dt_next"] <= temp_max_dt, f_next, base)
            scores = (1.0 - temp_eta) * base + temp_eta * (0.5 * (w_p + w_n))
        else:
            scores = base

        if clause_alpha > 0.0 and len(e["clauses_pe"]) >= 2:
            c_sum = np.zeros_like(scores)
            for c_pe, c_sig, cw_pe, cw_sig in zip(
                e["clauses_pe"], e["clauses_sig"], e["clauses_win_pe"], e["clauses_win_sig"]
            ):
                f_c = fuse_scores(c_pe, c_sig, w_pe=w_pe, method=method, beta=beta, kappa=kappa)
                if clause_win_gamma > 0.0:
                    f_cw = fuse_scores(cw_pe, cw_sig, w_pe=w_pe, method=method, beta=beta, kappa=kappa)
                    f_c = (1.0 - clause_win_gamma) * f_c + clause_win_gamma * f_cw
                c_sum += f_c
            scores = (1.0 - clause_alpha) * scores + clause_alpha * (c_sum / float(len(e["clauses_pe"])))

        k = min(50, scores.shape[0])
        part = np.argpartition(-scores, k - 1)[:k]
        ord_i = part[np.argsort(-scores[part])]

        gt_v = e["video"]
        ans_s = e["ans_set"]
        ex_s = e["exact_set"]
        r_tol, r_ex = 51, 51
        for rk, idx_l in enumerate(ord_i, start=1):
            if e["cand_vids"][idx_l] == gt_v:
                sc_val = int(e["cand_scenes"][idx_l])
                if r_tol > 50 and sc_val in ans_s:
                    r_tol = rk
                if r_ex > 50 and sc_val in ex_s:
                    r_ex = rk
                if r_tol <= 50 and r_ex <= 50:
                    break

        ranks_tol.append(r_tol)
        ranks_ex.append(r_ex)
        if return_details and r_tol > 5:
            top1_i = int(ord_i[0])
            in_shortlist = any((v == gt_v and int(s) in ans_s) for v, s in zip(e["cand_vids"], e["cand_scenes"]))
            details.append(
                {
                    "qid": e["qid"],
                    "query": e["query"][:160],
                    "q_en": e["q_en"][:160],
                    "gt_video": gt_v,
                    "gt_scenes": sorted(list(ans_s))[:7],
                    "rank_tol": r_tol,
                    "in_shortlist": in_shortlist,
                    "top1_pred": f"{e['cand_vids'][top1_i]}/scene_{int(e['cand_scenes'][top1_i])}",
                }
            )

    arr_t = np.asarray(ranks_tol) if ranks_tol else np.asarray([51])
    arr_e = np.asarray(ranks_ex) if ranks_ex else np.asarray([51])
    mrr10 = float(np.mean(np.where(arr_t <= 10, 1.0 / arr_t, 0.0)))
    mrr50 = float(np.mean(np.where(arr_t <= 50, 1.0 / arr_t, 0.0)))
    res = {
        "N": len(ranks_tol),
        "MRR@10": round(mrr10 * 100, 2),
        "MRR@50": round(mrr50 * 100, 2),
        "R@1": round(float(np.mean(arr_t <= 1)) * 100, 2),
        "R@5": round(float(np.mean(arr_t <= 5)) * 100, 2),
        "R@20": round(float(np.mean(arr_t <= 20)) * 100, 2),
        "R@50": round(float(np.mean(arr_t <= 50)) * 100, 2),
        "Exact@1": round(float(np.mean(arr_e <= 1)) * 100, 2),
        "Exact@5": round(float(np.mean(arr_e <= 5)) * 100, 2),
        "Exact@20": round(float(np.mean(arr_e <= 20)) * 100, 2),
    }
    if return_details:
        res["failures"] = details
    return res


def build_trake_cache(
    items: list[dict[str, Any]],
    pe_vecs: np.ndarray,
    sig_vecs: np.ndarray,
    store: CorpusMemoryStore,
    device: str,
    max_cand_videos: int = 50,
) -> list[dict[str, Any]]:
    if not items:
        return []
    t0 = time.time()
    needed_vids: list[int] = []
    vmap: dict[int, int] = {}
    for it in items:
        for vid in [it["ctx_vec_id"], *it["event_vec_ids"]]:
            if vid >= 0 and vid not in vmap:
                vmap[vid] = len(needed_vids)
                needed_vids.append(vid)

    pe_all = fast_matmul(pe_vecs[needed_vids], store.pe_matrix, device)
    sig_all = fast_matmul(sig_vecs[needed_vids], store.sig_matrix, device)

    vid_names = store.video_name_unique
    vid_rows_list = [store.video_to_indices[vn] for vn in vid_names]

    cache: list[dict[str, Any]] = []
    for it in items:
        ev_rows = [vmap[eid] for eid in it["event_vec_ids"]]
        ctx_row = vmap[it["ctx_vec_id"]] if it["ctx_vec_id"] >= 0 else -1
        m_ev = len(ev_rows)

        v_scores = np.zeros(len(vid_names), dtype=np.float32)
        for er in ev_rows:
            spe = pe_all[er]
            ssig = sig_all[er]
            for vi, r_idxs in enumerate(vid_rows_list):
                v_scores[vi] += float(np.max(spe[r_idxs])) + float(np.max(ssig[r_idxs]))

        top_v_ord = np.argsort(-v_scores)[:max_cand_videos]
        v_entries: list[dict[str, Any]] = []
        for vi in top_v_ord:
            vn = vid_names[int(vi)]
            r_idxs = vid_rows_list[int(vi)]
            v_entries.append(
                {
                    "video": vn,
                    "pts": store.pts_times_arr[r_idxs],
                    "fids": store.frame_ids_arr[r_idxs],
                    "scenes": store.scenes_arr[r_idxs],
                    "ev_pe": np.stack([pe_all[er, r_idxs] for er in ev_rows], axis=0),
                    "ev_sig": np.stack([sig_all[er, r_idxs] for er in ev_rows], axis=0),
                    "ctx_pe": pe_all[ctx_row, r_idxs] if ctx_row >= 0 else None,
                    "ctx_sig": sig_all[ctx_row, r_idxs] if ctx_row >= 0 else None,
                }
            )

        cache.append(
            {
                "qid": it["qid"],
                "tag": it["tag"],
                "query": it["query"],
                "video": it["video"],
                "fold": video_fold(it["video"]),
                "num_events": m_ev,
                "ans_sets": [set(a) for a in it["answer_scenes"]],
                "exact_sets": [set(a) for a in it["exact_scenes"]],
                "cand_videos": v_entries,
            }
        )

    del pe_all, sig_all
    print(f"[TRAKE CACHE] Precomputed {len(cache)} queries in {time.time() - t0:.1f}s")
    return cache


def eval_trake_config(
    cache: list[dict[str, Any]],
    *,
    method: str = "minmax",
    w_pe: float = 0.70,
    beta: float = 0.30,
    kappa: float = 60.0,
    ctx_weight: float = 0.0,
    lambda_span: float = 0.003,
    max_span: float = 300.0,
    agg: str = "mean",
    top_n_videos: int = 25,
    beam_size: int = 128,
    max_seq_per_video: int = 1,
    fold_filter: Optional[int] = None,
    return_details: bool = False,
) -> dict[str, Any]:
    ranks_tol: list[int] = []
    ranks_ex: list[int] = []
    ranks_vid: list[int] = []
    details: list[dict[str, Any]] = []
    use_min_agg = agg == "min"

    for q in cache:
        if fold_filter is not None and q["fold"] != fold_filter:
            continue

        m_ev = q["num_events"]
        v_list = q["cand_videos"]
        lengths = [ve["pts"].shape[0] for ve in v_list]
        offsets = np.cumsum([0] + lengths[:-1])

        cat_pe = np.concatenate([ve["ev_pe"] for ve in v_list], axis=1)
        cat_sig = np.concatenate([ve["ev_sig"] for ve in v_list], axis=1)
        if ctx_weight > 0.0 and v_list[0]["ctx_pe"] is not None:
            c_pe = np.concatenate([ve["ctx_pe"] for ve in v_list], axis=0)
            c_sig = np.concatenate([ve["ctx_sig"] for ve in v_list], axis=0)
            cat_pe = (1.0 - ctx_weight) * cat_pe + ctx_weight * c_pe[None, :]
            cat_sig = (1.0 - ctx_weight) * cat_sig + ctx_weight * c_sig[None, :]

        fused_ev = np.zeros_like(cat_pe, dtype=np.float32)
        for e_i in range(m_ev):
            fused_ev[e_i] = fuse_scores(cat_pe[e_i], cat_sig[e_i], w_pe=w_pe, method=method, beta=beta, kappa=kappa)

        v_qual: list[tuple[float, int]] = []
        for vi, ve in enumerate(v_list):
            off = int(offsets[vi])
            ln = lengths[vi]
            ev_m = [float(np.max(fused_ev[e_i, off : off + ln])) for e_i in range(m_ev)]
            if use_min_agg:
                vq = min(ev_m)
            elif agg == "mean_min":
                vq = 0.75 * float(np.mean(ev_m)) + 0.25 * min(ev_m)
            else:
                vq = float(np.mean(ev_m))
            v_qual.append((vq, vi))

        v_qual.sort(key=lambda x: x[0], reverse=True)
        picked_vis = [vi for _, vi in v_qual[: min(top_n_videos, len(v_qual))]]

        vid_cands: dict[str, dict[int, list[tuple[float, float, int, int]]]] = {}
        for vi in picked_vis:
            ve = v_list[vi]
            vn = ve["video"]
            off = int(offsets[vi])
            ln = lengths[vi]
            pts = ve["pts"]
            fids = ve["fids"]
            scs = ve["scenes"]
            vid_cands[vn] = {}
            for e_i in range(m_ev):
                v_sc = fused_ev[e_i, off : off + ln]
                kc = min(beam_size, ln)
                top_l = np.argpartition(-v_sc, kc - 1)[:kc]
                vid_cands[vn][e_i] = [(float(pts[i]), float(v_sc[i]), int(fids[i]), int(scs[i])) for i in top_l]

        seqs = solve_trake_sequences_dp(
            vid_cands,
            m_ev,
            top_k=50,
            max_span=max_span,
            lambda_span=lambda_span,
            agg="min" if use_min_agg else "mean",
            max_seq_per_video=max_seq_per_video,
        )

        gt_v = q["video"]
        ans_sets = q["ans_sets"]
        ex_sets = q["exact_sets"]
        r_tol, r_ex, r_vid = 51, 51, 51
        for rk, sq in enumerate(seqs, start=1):
            if sq["video_name"] == gt_v:
                if r_vid > 50:
                    r_vid = rk
                pred_scenes = sq["scenes"]
                if r_tol > 50 and len(pred_scenes) == m_ev and all(ps in ans_sets[i] for i, ps in enumerate(pred_scenes)):
                    r_tol = rk
                if r_ex > 50 and len(pred_scenes) == m_ev and all(ps in ex_sets[i] for i, ps in enumerate(pred_scenes)):
                    r_ex = rk
                if r_tol <= 50 and r_ex <= 50:
                    break

        ranks_tol.append(r_tol)
        ranks_ex.append(r_ex)
        ranks_vid.append(r_vid)
        if return_details and r_tol > 5:
            details.append(
                {
                    "qid": q["qid"],
                    "gt_video": gt_v,
                    "rank_seq_tol": r_tol,
                    "rank_video": r_vid,
                    "gt_in_top50_pool": any(ve["video"] == gt_v for ve in v_list),
                    "gt_in_dp_shortlist": any(v_list[vi]["video"] == gt_v for vi in picked_vis),
                    "top1_pred_video": seqs[0]["video_name"] if seqs else "NONE",
                }
            )

    arr_t = np.asarray(ranks_tol) if ranks_tol else np.asarray([51])
    arr_e = np.asarray(ranks_ex) if ranks_ex else np.asarray([51])
    arr_v = np.asarray(ranks_vid) if ranks_vid else np.asarray([51])
    mrr10 = float(np.mean(np.where(arr_t <= 10, 1.0 / arr_t, 0.0)))
    res = {
        "N": len(ranks_tol),
        "MRR@10": round(mrr10 * 100, 2),
        "seq@1": round(float(np.mean(arr_t <= 1)) * 100, 2),
        "seq@5": round(float(np.mean(arr_t <= 5)) * 100, 2),
        "seq@20": round(float(np.mean(arr_t <= 20)) * 100, 2),
        "seq@50": round(float(np.mean(arr_t <= 50)) * 100, 2),
        "vid@1": round(float(np.mean(arr_v <= 1)) * 100, 2),
        "vid@20": round(float(np.mean(arr_v <= 20)) * 100, 2),
        "ExactSeq@1": round(float(np.mean(arr_e <= 1)) * 100, 2),
        "ExactSeq@5": round(float(np.mean(arr_e <= 5)) * 100, 2),
    }
    if return_details:
        res["failures"] = details
    return res


def kis_objective(m: dict[str, Any]) -> float:
    return float(m["MRR@10"]) + 0.25 * float(m["R@1"]) + 0.20 * float(m["R@5"]) + 0.15 * float(m["R@20"])


def trake_objective(m: dict[str, Any]) -> float:
    return float(m["MRR@10"]) + 0.35 * float(m["seq@1"]) + 0.25 * float(m["seq@5"]) + 0.20 * float(m["seq@20"]) + 0.10 * float(m["seq@50"])


# ===========================================================================
# 5. MAIN ENTRYPOINT
# ===========================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pe-json", type=Path, nargs="*", default=None, help="Path(s) to embeddings_pe_core.json")
    parser.add_argument("--sig-json", type=Path, nargs="*", default=None, help="Path(s) to embeddings_siglip2.json")
    parser.add_argument("--testcase-dir", type=Path, default=SCRIPT_DIR / "testcase")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/kaggle/working/eval_output") if Path("/kaggle/working").exists() else (SCRIPT_DIR / "eval_logs"),
    )
    parser.add_argument("--self-test", action="store_true", help="Run fast synthetic self-test without loading 3GB JSONs")
    args = parser.parse_args()

    if args.self_test:
        # Quick self-test of fusion + vectorized exact DP
        cands = {
            "L21_V001": {
                0: [(10.0, 0.9, 250, 5), (25.0, 0.4, 625, 9)],
                1: [(18.0, 0.85, 450, 7), (40.0, 0.5, 1000, 12)],
                2: [(30.0, 0.95, 750, 10)],
            }
        }
        seqs = solve_trake_sequences_dp(cands, 3, top_k=5, lambda_span=0.003, max_span=300.0, agg="mean")
        assert seqs and seqs[0]["scenes"] == [5, 7, 10], f"Unexpected DP result: {seqs}"
        seqs_min = solve_trake_sequences_dp(cands, 3, top_k=5, lambda_span=0.003, max_span=300.0, agg="min")
        assert seqs_min and seqs_min[0]["scenes"] == [5, 7, 10], f"Unexpected MinMax DP result: {seqs_min}"
        f_sc = fuse_scores(np.array([0.2, 0.8]), np.array([0.3, 0.9]), method="rrf", w_pe=0.52)
        assert f_sc.shape == (2,) and f_sc[1] > f_sc[0]
        print("[SELF-TEST PASS] Vectorized DP (mean & min) + RRF/MinMax fusion verified.")
        return

    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INIT] Device={device} | Torch={torch.__version__} | CUDA_devices={torch.cuda.device_count()}")

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    pe_paths = list(args.pe_json or [])
    sig_paths = list(args.sig_json or [])
    if not pe_paths or not sig_paths:
        auto_pe, auto_sig = auto_discover_embedding_jsons([Path("/kaggle/input"), SCRIPT_DIR])
        pe_paths = pe_paths or auto_pe
        sig_paths = sig_paths or auto_sig
    if not pe_paths or not sig_paths:
        raise FileNotFoundError(
            "Could not auto-find embeddings_pe_core.json / embeddings_siglip2.json under /kaggle/input. "
            "Attach your embedding dataset on Kaggle or pass --pe-json <path> --sig-json <path>."
        )

    tc = args.testcase_dir
    datasets = {
        "train_kis_clean": load_kis_csv(tc / "data_train" / "kis_dev_clean.csv", "train_kis"),
        "train_kis_excel": load_kis_csv(tc / "data_train" / "kis_excel.csv", "train_kis_xl"),
        "train_trake_clean": load_trake_csv(tc / "data_train" / "trake_dev_clean.csv", "train_trake"),
        "train_trake_excel": load_trake_csv(tc / "data_train" / "trake_excel.csv", "train_trake_xl"),
        "test_kis_csv": load_kis_csv(tc / "data_test" / "kis.csv", "test_kis"),
        "test_kis_excel": load_kis_csv(tc / "data_test" / "kis_excel.csv", "test_kis_xl"),
        "test_trake_csv": load_trake_csv(tc / "data_test" / "trake.csv", "test_trake"),
        "test_trake_excel": load_trake_csv(tc / "data_test" / "trake_excel.csv", "test_trake_xl"),
    }
    for k, v in datasets.items():
        print(f"[DATA] {k:20s}: {len(v):4d} queries")

    vi_pool: set[str] = set()
    for items in datasets.values():
        for it in items:
            if "clauses" in it:
                if is_vietnamese(it["query"]):
                    vi_pool.add(it["query"])
                for c in it["clauses"]:
                    if is_vietnamese(c):
                        vi_pool.add(c)
                for m in range(1, len(it["clauses"]) + 1):
                    cum = " ".join(it["clauses"][:m])
                    if is_vietnamese(cum):
                        vi_pool.add(cum)
            else:
                for txt in [it["query"], it["context_query"], *it["events"]]:
                    if is_vietnamese(txt):
                        vi_pool.add(txt)

    trans_map = load_or_translate_vi(
        sorted(vi_pool),
        [tc / "translation_cache_vi_en.json", SCRIPT_DIR / "eval_logs" / "translation_cache.json", out_dir / "translation_cache.json"],
        out_dir / "translation_cache.json",
    )

    def to_en(txt: str) -> str:
        txt = (txt or "").strip()
        return trans_map.get(txt, txt) if (txt and is_vietnamese(txt)) else txt

    unique_texts: list[str] = []
    text_to_id: dict[str, int] = {}

    def reg(txt: str) -> int:
        txt = (txt or "").strip()
        if not txt:
            return -1
        if txt not in text_to_id:
            text_to_id[txt] = len(unique_texts)
            unique_texts.append(txt)
        return text_to_id[txt]

    for items in datasets.values():
        for it in items:
            if "clauses" in it:
                q_en = to_en(it["query"])
                it["q_en"] = q_en
                it["q_vec_id"] = reg(q_en)
                it["clause_en"] = [to_en(c) for c in it["clauses"]]
                it["clause_vec_ids"] = [reg(c_en) for c_en in it["clause_en"] if c_en]
                it["cum_vec_ids"] = [reg(to_en(" ".join(it["clauses"][:m]))) for m in range(1, len(it["clauses"]) + 1)]
            else:
                q_en = to_en(it["query"])
                ctx_en = to_en(it["context_query"]) or q_en
                ev_en = [to_en(e) for e in it["events"]]
                it["q_en"] = q_en
                it["ctx_en"] = ctx_en
                it["events_en"] = ev_en
                it["q_vec_id"] = reg(q_en)
                it["ctx_vec_id"] = reg(ctx_en)
                it["event_vec_ids"] = [reg(e) for e in ev_en]

    pe_vecs, sig_vecs = encode_queries_gpu_or_cpu(unique_texts, out_dir, device)
    store = load_corpus_from_jsons_or_cache(pe_paths, sig_paths, out_dir / "corpus_cache")
    prev_idx, next_idx, dt_prev, dt_next = build_neighbor_arrays(store)

    train_kis_items = datasets["train_kis_clean"] + datasets["train_kis_excel"]
    train_trake_items = datasets["train_trake_clean"] + datasets["train_trake_excel"]

    kis_train_cache = build_kis_cache(
        train_kis_items, pe_vecs, sig_vecs, store, prev_idx, next_idx, dt_prev, dt_next, device, shortlist_L=1024
    )
    kis_xl_train_cache = [c for c in kis_train_cache if c["tag"] == "train_kis_xl"]
    trake_train_cache = build_trake_cache(train_trake_items, pe_vecs, sig_vecs, store, device, max_cand_videos=50)

    history_rows: list[dict[str, Any]] = []

    def log_run(task: str, name: str, cfg: dict[str, Any], metrics: dict[str, Any]) -> None:
        history_rows.append({"task": task, "name": name, **cfg, **{k: v for k, v in metrics.items() if k != "failures"}})

    print("\n================ STAGE 2A: KIS BASELINES & CONTINUOUS TUNING (TRAIN ONLY) ================")
    for bname, bcfg in [
        ("PE-Core Only", {"method": "pe_only", "w_pe": 1.0}),
        ("SigLIP2 Only", {"method": "sig_only", "w_pe": 0.0}),
        ("Z-Score 50/50", {"method": "zscore", "w_pe": 0.50}),
        ("RRF (k=60, 50/50)", {"method": "rrf", "w_pe": 0.50, "kappa": 60.0}),
        ("Prev Default (MinMax 70/30)", {"method": "minmax", "w_pe": 0.70}),
    ]:
        m = eval_kis_config(kis_train_cache, **bcfg)
        log_run("KIS_TRAIN", bname, bcfg, m)
        print(f"  {bname:28s} | MRR@10={m['MRR@10']:5.2f} | R@1={m['R@1']:5.2f} | R@5={m['R@5']:5.2f} | R@20={m['R@20']:5.2f} | R@50={m['R@50']:5.2f}")

    best_kis_cfg: dict[str, Any] = {
        "method": "minmax", "w_pe": 0.70, "beta": 0.30, "kappa": 60.0,
        "temp_eta": 0.0, "temp_max_dt": 6.0, "clause_alpha": 0.0, "clause_win_gamma": 0.0,
    }
    best_kis_obj = -1.0

    for method in ["minmax", "zscore", "hybrid", "rrf"]:
        betas = [0.15, 0.30, 0.50, 0.80] if method == "hybrid" else [0.30]
        kappas = [20.0, 40.0, 60.0, 100.0] if method in ("hybrid", "rrf") else [60.0]
        for beta in betas:
            for kappa in kappas:
                for w_pe in [round(x * 0.05, 2) for x in range(3, 19)]:
                    cfg = {**best_kis_cfg, "method": method, "w_pe": w_pe, "beta": beta, "kappa": kappa}
                    m = eval_kis_config(kis_train_cache, **cfg)
                    obj = kis_objective(m)
                    log_run("KIS_SWEEP_R1", f"{method}_w{w_pe}_b{beta}_k{kappa}", cfg, m)
                    if obj > best_kis_obj:
                        best_kis_obj, best_kis_cfg = obj, cfg

    center_w = best_kis_cfg["w_pe"]
    for delta in [round(d * 0.01, 2) for d in range(-7, 8)]:
        w_cand = round(min(0.95, max(0.05, center_w + delta)), 2)
        cfg = {**best_kis_cfg, "w_pe": w_cand}
        m = eval_kis_config(kis_train_cache, **cfg)
        obj = kis_objective(m)
        log_run("KIS_SWEEP_R2_FINEW", f"fine_w{w_cand}", cfg, m)
        if obj > best_kis_obj:
            best_kis_obj, best_kis_cfg = obj, cfg

    for eta in [0.0, 0.04, 0.08, 0.12, 0.16, 0.22]:
        for max_dt in [3.5, 6.0, 10.0]:
            cfg = {**best_kis_cfg, "temp_eta": eta, "temp_max_dt": max_dt}
            m = eval_kis_config(kis_train_cache, **cfg)
            obj = kis_objective(m)
            log_run("KIS_SWEEP_R3_TEMP", f"eta{eta}_dt{max_dt}", cfg, m)
            if obj > best_kis_obj:
                best_kis_obj, best_kis_cfg = obj, cfg

    best_clause_obj = -1.0
    for c_alpha in [0.0, 0.25, 0.40, 0.55, 0.70]:
        for c_gamma in [0.0, 0.30, 0.55, 0.75]:
            cfg = {**best_kis_cfg, "clause_alpha": c_alpha, "clause_win_gamma": c_gamma}
            m_all = eval_kis_config(kis_train_cache, **cfg)
            m_xl = eval_kis_config(kis_xl_train_cache, **cfg)
            comb_obj = kis_objective(m_all) + 0.35 * kis_objective(m_xl)
            log_run("KIS_SWEEP_R4_CLAUSE", f"ca{c_alpha}_cg{c_gamma}", cfg, m_all)
            if comb_obj > best_clause_obj:
                best_clause_obj, best_kis_cfg = comb_obj, cfg

    cv_scores = [eval_kis_config(kis_train_cache, **best_kis_cfg, fold_filter=f)["MRR@10"] for f in range(5)]
    kis_best_train = eval_kis_config(kis_train_cache, **best_kis_cfg, return_details=True)
    kis_xl_best = eval_kis_config(kis_xl_train_cache, **best_kis_cfg)
    kis_xl_prev = eval_kis_config(kis_xl_train_cache, method="minmax", w_pe=0.70)
    print(f"  [BEST KIS CONFIG] {best_kis_cfg}")
    print(f"  [KIS TRAIN ALL ] MRR@10={kis_best_train['MRR@10']:5.2f} (5-fold CV={np.mean(cv_scores):.2f}±{np.std(cv_scores):.2f}) | R@1={kis_best_train['R@1']:5.2f} | R@5={kis_best_train['R@5']:5.2f} | R@20={kis_best_train['R@20']:5.2f} | R@50={kis_best_train['R@50']:5.2f}")
    print(f"  [KIS EXCEL VI  ] Prev R@1/R@5/R@20 = {kis_xl_prev['R@1']}/{kis_xl_prev['R@5']}/{kis_xl_prev['R@20']} -> Tuned = {kis_xl_best['R@1']}/{kis_xl_best['R@5']}/{kis_xl_best['R@20']}")

    print("\n================ STAGE 2B: TRAKE BASELINES & CONTINUOUS TUNING (TRAIN ONLY) ================")
    for bname, bcfg in [
        ("Z-Score 50/50 (max_seq=3)", {"method": "zscore", "w_pe": 0.50, "max_seq_per_video": 3, "top_n_videos": 20}),
        ("Prev E4 DP 70/30 (max_seq=3)", {"method": "minmax", "w_pe": 0.70, "lambda_span": 0.003, "max_span": 300.0, "max_seq_per_video": 3, "top_n_videos": 20}),
        ("E4 DP 70/30 (max_seq=1, top50v)", {"method": "minmax", "w_pe": 0.70, "lambda_span": 0.003, "max_span": 300.0, "max_seq_per_video": 1, "top_n_videos": 50}),
    ]:
        m = eval_trake_config(trake_train_cache, **bcfg)
        log_run("TRAKE_TRAIN", bname, bcfg, m)
        print(f"  {bname:33s} | MRR@10={m['MRR@10']:5.2f} | seq@1={m['seq@1']:5.2f} | seq@5={m['seq@5']:5.2f} | seq@20={m['seq@20']:5.2f} | seq@50={m['seq@50']:5.2f}")

    best_trake_cfg: dict[str, Any] = {
        "method": "minmax", "w_pe": 0.70, "beta": 0.30, "kappa": 60.0, "ctx_weight": 0.0,
        "lambda_span": 0.003, "max_span": 300.0, "agg": "mean", "top_n_videos": 50, "beam_size": 128, "max_seq_per_video": 1,
    }
    best_trake_obj = -1.0

    for method in ["minmax", "zscore", "hybrid", "rrf"]:
        for max_seq in [1, 2, 3]:
            for w_pe in [0.45, 0.55, 0.65, 0.70, 0.75, 0.80, 0.85]:
                cfg = {**best_trake_cfg, "method": method, "w_pe": w_pe, "max_seq_per_video": max_seq}
                m = eval_trake_config(trake_train_cache, **cfg)
                obj = trake_objective(m)
                log_run("TRAKE_SWEEP_R1", f"{method}_w{w_pe}_ms{max_seq}", cfg, m)
                if obj > best_trake_obj:
                    best_trake_obj, best_trake_cfg = obj, cfg

    for agg in ["mean", "mean_min", "min"]:
        for max_sp in [180.0, 240.0, 300.0, 420.0, 600.0, 0.0]:
            for lam in [0.0, 0.0005, 0.0015, 0.003, 0.006, 0.012, 0.020]:
                cfg = {**best_trake_cfg, "agg": agg, "max_span": max_sp, "lambda_span": lam}
                m = eval_trake_config(trake_train_cache, **cfg)
                obj = trake_objective(m)
                log_run("TRAKE_SWEEP_R2", f"{agg}_sp{max_sp}_l{lam}", cfg, m)
                if obj > best_trake_obj:
                    best_trake_obj, best_trake_cfg = obj, cfg

    center_tw = best_trake_cfg["w_pe"]
    for ctx_w in [0.0, 0.05, 0.10, 0.15, 0.22, 0.30]:
        for w_pe in sorted({round(min(0.92, max(0.35, center_tw + d)), 2) for d in (-0.04, -0.02, 0.0, 0.02, 0.04)}):
            for top_nv in [30, 50]:
                cfg = {**best_trake_cfg, "ctx_weight": ctx_w, "w_pe": w_pe, "top_n_videos": top_nv}
                m = eval_trake_config(trake_train_cache, **cfg)
                obj = trake_objective(m)
                log_run("TRAKE_SWEEP_R3", f"ctx{ctx_w}_w{w_pe}_nv{top_nv}", cfg, m)
                if obj > best_trake_obj:
                    best_trake_obj, best_trake_cfg = obj, cfg

    t_cv = [eval_trake_config(trake_train_cache, **best_trake_cfg, fold_filter=f)["seq@1"] for f in range(5)]
    trake_best_train = eval_trake_config(trake_train_cache, **best_trake_cfg, return_details=True)
    print(f"  [BEST TRAKE CONFIG] {best_trake_cfg}")
    print(f"  [TRAKE TRAIN ALL  ] MRR@10={trake_best_train['MRR@10']:5.2f} | seq@1={trake_best_train['seq@1']:5.2f} (5-fold CV={np.mean(t_cv):.2f}±{np.std(t_cv):.2f}) | seq@5={trake_best_train['seq@5']:5.2f} | seq@20={trake_best_train['seq@20']:5.2f} | seq@50={trake_best_train['seq@50']:5.2f}")

    print("\n================ STAGE 3: BLIND HOLD-OUT DATA_TEST VERIFICATION (RUN ONCE) ================")
    test_kis_all = datasets["test_kis_csv"] + datasets["test_kis_excel"]
    test_trake_all = datasets["test_trake_csv"] + datasets["test_trake_excel"]
    kis_test_cache = build_kis_cache(
        test_kis_all, pe_vecs, sig_vecs, store, prev_idx, next_idx, dt_prev, dt_next, device, shortlist_L=1024
    )
    trake_test_cache = build_trake_cache(test_trake_all, pe_vecs, sig_vecs, store, device, max_cand_videos=50)

    kis_test_z50 = eval_kis_config(kis_test_cache, method="zscore", w_pe=0.50)
    kis_test_prev = eval_kis_config(kis_test_cache, method="minmax", w_pe=0.70)
    kis_test_best = eval_kis_config(kis_test_cache, **best_kis_cfg)
    kis_test_xl_best = eval_kis_config([c for c in kis_test_cache if c["tag"] == "test_kis_xl"], **best_kis_cfg)

    trake_test_z50 = eval_trake_config(trake_test_cache, method="zscore", w_pe=0.50, max_seq_per_video=3, top_n_videos=20)
    trake_test_prev = eval_trake_config(
        trake_test_cache, method="minmax", w_pe=0.70, lambda_span=0.003, max_span=300.0, max_seq_per_video=3, top_n_videos=20
    )
    trake_test_best = eval_trake_config(trake_test_cache, **best_trake_cfg)
    trake_test_xl_best = eval_trake_config([c for c in trake_test_cache if c["tag"] == "test_trake_xl"], **best_trake_cfg)

    print(f"  [TEST KIS N={kis_test_best['N']}]")
    print(f"    Z-Score 50/50    : MRR@10={kis_test_z50['MRR@10']:5.2f} | R@1={kis_test_z50['R@1']:5.2f} | R@5={kis_test_z50['R@5']:5.2f} | R@20={kis_test_z50['R@20']:5.2f} | R@50={kis_test_z50['R@50']:5.2f}")
    print(f"    Prev MinMax 70/30: MRR@10={kis_test_prev['MRR@10']:5.2f} | R@1={kis_test_prev['R@1']:5.2f} | R@5={kis_test_prev['R@5']:5.2f} | R@20={kis_test_prev['R@20']:5.2f} | R@50={kis_test_prev['R@50']:5.2f}")
    print(f"    Tuned Best       : MRR@10={kis_test_best['MRR@10']:5.2f} | R@1={kis_test_best['R@1']:5.2f} | R@5={kis_test_best['R@5']:5.2f} | R@20={kis_test_best['R@20']:5.2f} | R@50={kis_test_best['R@50']:5.2f}")
    print(f"    Excel Test VI (3): R@1={kis_test_xl_best['R@1']:5.2f} | R@5={kis_test_xl_best['R@5']:5.2f} | R@20={kis_test_xl_best['R@20']:5.2f} | R@50={kis_test_xl_best['R@50']:5.2f}")

    print(f"  [TEST TRAKE N={trake_test_best['N']}]")
    print(f"    Z-Score 50/50    : MRR@10={trake_test_z50['MRR@10']:5.2f} | seq@1={trake_test_z50['seq@1']:5.2f} | seq@5={trake_test_z50['seq@5']:5.2f} | seq@20={trake_test_z50['seq@20']:5.2f} | seq@50={trake_test_z50['seq@50']:5.2f}")
    print(f"    Prev E4 DP 70/30 : MRR@10={trake_test_prev['MRR@10']:5.2f} | seq@1={trake_test_prev['seq@1']:5.2f} | seq@5={trake_test_prev['seq@5']:5.2f} | seq@20={trake_test_prev['seq@20']:5.2f} | seq@50={trake_test_prev['seq@50']:5.2f}")
    print(f"    Tuned Best       : MRR@10={trake_test_best['MRR@10']:5.2f} | seq@1={trake_test_best['seq@1']:5.2f} | seq@5={trake_test_best['seq@5']:5.2f} | seq@20={trake_test_best['seq@20']:5.2f} | seq@50={trake_test_best['seq@50']:5.2f}")
    print(f"    Excel Test VI (4): seq@1={trake_test_xl_best['seq@1']:5.2f} | seq@5={trake_test_xl_best['seq@5']:5.2f} | seq@20={trake_test_xl_best['seq@20']:5.2f} | seq@50={trake_test_xl_best['seq@50']:5.2f}")

    # Write output files + ready-to-import selected_search.json + zip archive
    if history_rows:
        keys = sorted({k for r in history_rows for k in r.keys()})
        with (out_dir / "tuning_history.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(history_rows)

    train_errors = {
        "kis_train_miss_top5_count": len(kis_best_train["failures"]),
        "kis_shortlist_miss_count": sum(1 for x in kis_best_train["failures"] if not x["in_shortlist"]),
        "kis_sample_failures": kis_best_train["failures"][:25],
        "trake_train_miss_top5_count": len(trake_best_train["failures"]),
        "trake_pool50_miss_count": sum(1 for x in trake_best_train["failures"] if not x["gt_in_top50_pool"]),
        "trake_sample_failures": trake_best_train["failures"][:25],
    }
    (out_dir / "train_error_analysis.json").write_text(json.dumps(train_errors, ensure_ascii=False, indent=2), encoding="utf-8")

    selected_search = {
        "kis": best_kis_cfg,
        "trake": best_trake_cfg,
    }
    (out_dir / "selected_search.json").write_text(json.dumps(selected_search, indent=2), encoding="utf-8")

    final_report = {
        "device": device,
        "total_runs_evaluated": len(history_rows),
        "elapsed_sec": round(time.time() - t_start, 1),
        "best_kis_config": best_kis_cfg,
        "best_trake_config": best_trake_cfg,
        "kis_train": {k: v for k, v in kis_best_train.items() if k != "failures"},
        "kis_train_excel_vi": kis_xl_best,
        "trake_train": {k: v for k, v in trake_best_train.items() if k != "failures"},
        "kis_test_comparison": {
            "zscore_50_50": kis_test_z50,
            "prev_minmax_70_30": kis_test_prev,
            "tuned_best": kis_test_best,
            "excel_vi_3": kis_test_xl_best,
        },
        "trake_test_comparison": {
            "zscore_50_50": trake_test_z50,
            "prev_e4_dp_70_30": trake_test_prev,
            "tuned_best": trake_test_best,
            "excel_vi_4": trake_test_xl_best,
        },
    }
    (out_dir / "final_benchmark_report.json").write_text(json.dumps(final_report, ensure_ascii=False, indent=2), encoding="utf-8")

    zip_out = (Path("/kaggle/working") if Path("/kaggle/working").exists() else out_dir) / "eval_results.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in ("final_benchmark_report.json", "selected_search.json", "tuning_history.csv", "train_error_analysis.json"):
            fp = out_dir / fn
            if fp.is_file():
                zf.write(fp, arcname=fn)

    print(f"\n[ALL DONE] {len(history_rows)} runs in {time.time() - t_start:.1f}s -> {zip_out}")


if __name__ == "__main__":
    main()
