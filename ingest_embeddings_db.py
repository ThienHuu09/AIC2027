"""Ingest PE-Core + SigLIP2 (and/or legacy CLIP + ASR + OCR) JSON embeddings into HybridSearchStore.

Populates:
1. Dense Vector Store (FAISS IndexFlatIP/IVFFlat + fp16 NumPy memmap):
   - pe_core_fp16.npy + pe_core.faiss (1024-d)
   - siglip2_fp16.npy + siglip2.faiss (768-d)
   - legacy_clip_fp16.npy + legacy_clip.faiss (optional 1024-d fallback)
   - asr_fp16.npy + asr.faiss (768-d EmbeddingGemma)
2. Document & Full-Text BM25 Store:
   - Embedded SQLite + FTS5 BM25 (search_db/metadata.sqlite) — always written
   - MongoDB (MONGO_URI, db=aic_search) — auto-populated if mongod is running
   - Elasticsearch (ES_HOST, aic_keyframes / aic_asr / aic_ocr) — auto-populated if ES is running

Usage examples:
  # Ingest PE-Core + SigLIP2 (Batch 1, and optional Batch 2) + FinalASR:
  python ingest_embeddings_db.py \
      --pe-json embeddings_pe_core.json \
      --sig-json embeddings_siglip2.json \
      --asr-json C:\\AIC2026\\FinalASR.json

  # Ingest Batch 1 + Batch 2 PE-Core & SigLIP2 together (auto-deduplicated by (video_name, scene)):
  python ingest_embeddings_db.py \
      --pe-json b1_pe_core.json --pe-json-b2 b2_pe_core.json \
      --sig-json b1_siglip2.json --sig-json-b2 b2_siglip2.json \
      --asr-json C:\\AIC2026\\FinalASR.json

  # Push existing metadata/ASR/OCR from SQLite into newly started MongoDB or Elasticsearch:
  python ingest_embeddings_db.py --sync-external-only
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sqlite3
import time
from pathlib import Path
from typing import Any, Iterator, Optional

import ijson
import numpy as np

from search_db import (
    SQLITE_SCHEMA,
    canonical_video_name,
    extract_scene_number,
    fold_vietnamese,
)

try:
    import faiss
except ImportError:
    faiss = None


def load_cached_hashes(hash_pkl_path: Path) -> dict[str, str]:
    """Return {normalized_image_path: sha256} from existing hash_index.pkl if available."""
    if not hash_pkl_path.is_file():
        return {}
    try:
        with hash_pkl_path.open("rb") as f:
            data = pickle.load(f)
        idx = data.get("index", {})
        path_to_sha: dict[str, str] = {}
        for sha, meta in idx.items():
            ipath = str(meta.get("image_path") or "").replace("\\", "/")
            if ipath:
                path_to_sha[ipath] = str(sha)
        print(f"[HASH] Reused {len(path_to_sha):,} pre-computed SHA-256 hashes from {hash_pkl_path}")
        return path_to_sha
    except Exception as exc:
        print(f"[WARN] Could not read {hash_pkl_path}: {exc}")
        return {}


def stream_json_items(paths: list[Path]) -> Iterator[dict[str, Any]]:
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"Embedding JSON not found: {p}")
        with p.open("rb") as f:
            for item in ijson.items(f, "item", use_float=True):
                yield item


def count_and_check_dim(paths: list[Path], label: str) -> tuple[int, int]:
    total = 0
    dim: Optional[int] = None
    seen_keys: set[tuple[str, int]] = set()
    for p in paths:
        print(f"[{label}] Scanning {p} ...")
        with p.open("rb") as f:
            for item in ijson.items(f, "item", use_float=True):
                emb = item.get("embedding")
                if not emb:
                    raise ValueError(f"[{label}] Empty embedding in {p} at row {total}")
                if dim is None:
                    dim = len(emb)
                elif len(emb) != dim:
                    raise ValueError(f"[{label}] Dimension mismatch in {p}: expected {dim}, got {len(emb)}")
                vid = canonical_video_name(item["video_name"])
                sc = extract_scene_number(item["image_path"])
                key = (vid, sc)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                total += 1
    if total == 0 or dim is None:
        raise ValueError(f"[{label}] No valid records found in {paths}")
    print(f"[{label}] Verified {total:,} unique keyframes, dim={dim}")
    return total, dim


def build_faiss_from_fp16_mmap(
    fp16_path: Path,
    faiss_out: Path,
    *,
    index_type: str = "FLAT",
) -> None:
    if faiss is None:
        print("[WARN] faiss-cpu not installed; skipping .faiss index build.")
        return
    t0 = time.time()
    mat_fp16 = np.load(fp16_path, mmap_mode="r", allow_pickle=False)
    n, d = mat_fp16.shape
    faiss.omp_set_num_threads(os.cpu_count() or 4)

    if index_type.upper() == "IVF" and n >= 16384:
        nlist = min(1024, max(64, int(np.sqrt(n))))
        quantizer = faiss.IndexFlatIP(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
        train_step = max(1, n // 65536)
        train_vecs = np.ascontiguousarray(mat_fp16[::train_step], dtype=np.float32)
        index.train(train_vecs)
        del train_vecs
    else:
        index = faiss.IndexFlatIP(d)

    chunk = 16384
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        block = np.ascontiguousarray(mat_fp16[s:e], dtype=np.float32)
        index.add(block)

    faiss.write_index(index, str(faiss_out))
    print(f"[FAISS] Saved {faiss_out.name} ({n:,} x {d}, {index_type}) in {time.time() - t0:.1f}s")


def ingest_dual_models(
    pe_paths: list[Path],
    sig_paths: list[Path],
    db_dir: Path,
    path_to_sha: dict[str, str],
    faiss_type: str,
) -> list[tuple[int, str, int, int, float, str, Optional[str]]]:
    n_pe, d_pe = count_and_check_dim(pe_paths, "PE-Core")
    n_sig, d_sig = count_and_check_dim(sig_paths, "SigLIP2")
    if n_pe != n_sig:
        raise AssertionError(f"Unique keyframe count mismatch: PE-Core={n_pe} vs SigLIP2={n_sig}")

    pe_npy = db_dir / "pe_core_fp16.npy"
    sig_npy = db_dir / "siglip2_fp16.npy"
    pe_mm = np.lib.format.open_memmap(pe_npy, mode="w+", dtype=np.float16, shape=(n_pe, d_pe))
    sig_mm = np.lib.format.open_memmap(sig_npy, mode="w+", dtype=np.float16, shape=(n_sig, d_sig))

    seen_keys: set[tuple[str, int]] = set()
    kf_rows: list[tuple[int, str, int, int, float, str, Optional[str]]] = []
    pe_it = stream_json_items(pe_paths)
    sig_it = stream_json_items(sig_paths)

    write_idx = 0
    for pe_row, sig_row in zip(pe_it, sig_it):
        vid_pe = canonical_video_name(pe_row["video_name"])
        vid_sig = canonical_video_name(sig_row["video_name"])
        ipath_pe = str(pe_row["image_path"]).replace("\\", "/")
        ipath_sig = str(sig_row["image_path"]).replace("\\", "/")
        sc_pe = extract_scene_number(ipath_pe)
        sc_sig = extract_scene_number(ipath_sig)
        if (vid_pe, sc_pe, int(pe_row["frame_id"])) != (vid_sig, sc_sig, int(sig_row["frame_id"])):
            raise AssertionError(
                f"PE-Core / SigLIP2 row misalignment at write_idx={write_idx}: "
                f"{(vid_pe, sc_pe, pe_row['frame_id'])} != {(vid_sig, sc_sig, sig_row['frame_id'])}"
            )
        key = (vid_pe, sc_pe)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        v_pe = np.asarray(pe_row["embedding"], dtype=np.float32)
        v_sig = np.asarray(sig_row["embedding"], dtype=np.float32)
        if not (np.all(np.isfinite(v_pe)) and np.all(np.isfinite(v_sig))):
            raise ValueError(f"Non-finite vector at {key}")
        v_pe /= max(float(np.linalg.norm(v_pe)), 1e-12)
        v_sig /= max(float(np.linalg.norm(v_sig)), 1e-12)

        pe_mm[write_idx] = v_pe.astype(np.float16)
        sig_mm[write_idx] = v_sig.astype(np.float16)
        sha = path_to_sha.get(ipath_pe)
        kf_rows.append((write_idx, vid_pe, sc_pe, int(pe_row["frame_id"]), float(pe_row["pts_time"]), ipath_pe, sha))
        write_idx += 1
        if write_idx % 25000 == 0:
            print(f"[INGEST] Written {write_idx:,}/{n_pe:,} dual-model keyframes...")

    pe_mm.flush()
    sig_mm.flush()
    del pe_mm, sig_mm

    build_faiss_from_fp16_mmap(pe_npy, db_dir / "pe_core.faiss", index_type=faiss_type)
    build_faiss_from_fp16_mmap(sig_npy, db_dir / "siglip2.faiss", index_type=faiss_type)
    return kf_rows


def ingest_single_model(
    json_paths: list[Path],
    slot_name: str,
    db_dir: Path,
    path_to_sha: dict[str, str],
    faiss_type: str,
) -> list[tuple[int, str, int, int, float, str, Optional[str]]]:
    n_rows, dim = count_and_check_dim(json_paths, slot_name)
    npy_path = db_dir / f"{slot_name}_fp16.npy"
    mm = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.float16, shape=(n_rows, dim))

    seen_keys: set[tuple[str, int]] = set()
    kf_rows: list[tuple[int, str, int, int, float, str, Optional[str]]] = []
    write_idx = 0

    for row in stream_json_items(json_paths):
        vid = canonical_video_name(row["video_name"])
        ipath = str(row["image_path"]).replace("\\", "/")
        sc = extract_scene_number(ipath)
        key = (vid, sc)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        vec = np.asarray(row["embedding"], dtype=np.float32)
        if not np.all(np.isfinite(vec)):
            raise ValueError(f"Non-finite vector at {key}")
        vec /= max(float(np.linalg.norm(vec)), 1e-12)
        mm[write_idx] = vec.astype(np.float16)

        sha = path_to_sha.get(ipath)
        kf_rows.append((write_idx, vid, sc, int(row["frame_id"]), float(row["pts_time"]), ipath, sha))
        write_idx += 1
        if write_idx % 25000 == 0:
            print(f"[INGEST] Written {write_idx:,}/{n_rows:,} {slot_name} keyframes...")

    mm.flush()
    del mm
    build_faiss_from_fp16_mmap(npy_path, db_dir / f"{slot_name}.faiss", index_type=faiss_type)
    return kf_rows


def ingest_asr_json(
    asr_path: Path,
    db_dir: Path,
) -> list[tuple[int, str, int, float, float, float, str, str, str, str]]:
    print(f"[ASR] Scanning {asr_path} ...")
    count = 0
    dim: Optional[int] = None
    with asr_path.open("rb") as f:
        for item in ijson.items(f, "item", use_float=True):
            emb = item.get("embedding")
            txt = (item.get("text") or "").strip()
            if not emb or not txt:
                continue
            if dim is None:
                dim = len(emb)
            count += 1
    if count == 0 or dim is None:
        print("[ASR] No valid ASR rows found.")
        return []

    print(f"[ASR] Writing {count:,} ASR segments (dim={dim})...")
    npy_path = db_dir / "asr_fp16.npy"
    mm = np.lib.format.open_memmap(npy_path, mode="w+", dtype=np.float16, shape=(count, dim))
    asr_rows: list[tuple[int, str, int, float, float, float, str, str, str, str]] = []

    seg_id = 0
    with asr_path.open("rb") as f:
        for item in ijson.items(f, "item", use_float=True):
            emb = item.get("embedding")
            txt = (item.get("text") or "").strip()
            if not emb or not txt:
                continue
            vec = np.asarray(emb, dtype=np.float32)
            vec /= max(float(np.linalg.norm(vec)), 1e-12)
            mm[seg_id] = vec.astype(np.float16)

            vid = canonical_video_name(item.get("video_name", ""))
            fid = int(item.get("frame_id", 0))
            pts = float(item.get("pts_time", 0.0))
            a_start = float(item.get("asr_start", pts))
            a_end = float(item.get("asr_end", pts))
            ipath = str(item.get("image_path") or "").replace("\\", "/")
            apath = str(item.get("audio_path") or "")
            asr_rows.append((seg_id, vid, fid, pts, a_start, a_end, ipath, apath, txt, fold_vietnamese(txt)))
            seg_id += 1
            if seg_id % 25000 == 0:
                print(f"[ASR] Written {seg_id:,}/{count:,} segments...")

    mm.flush()
    del mm
    build_faiss_from_fp16_mmap(npy_path, db_dir / "asr.faiss", index_type="FLAT")
    return asr_rows


def write_sqlite_store(
    sqlite_path: Path,
    kf_rows: list[tuple[int, str, int, int, float, str, Optional[str]]],
    asr_rows: list[tuple[int, str, int, float, float, float, str, str, str, str]],
) -> None:
    t0 = time.time()
    sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(sqlite_path) as con:
        con.executescript(SQLITE_SCHEMA)
        if kf_rows:
            con.execute("DELETE FROM keyframes")
            con.executemany(
                "INSERT INTO keyframes(row_id, video_name, scene, frame_id, pts_time, image_path, sha256) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                kf_rows,
            )
        if asr_rows:
            con.execute("DELETE FROM asr_segments")
            con.executemany(
                "INSERT INTO asr_segments("
                "seg_id, video_name, frame_id, pts_time, asr_start, asr_end, image_path, audio_path, text, text_fold"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                asr_rows,
            )
            con.execute("INSERT INTO asr_fts(asr_fts) VALUES('rebuild')")
        con.commit()
    print(
        f"[SQLite+FTS5] Populated {sqlite_path} ({len(kf_rows):,} keyframes, {len(asr_rows):,} ASR) "
        f"in {time.time() - t0:.1f}s"
    )


def sync_to_mongodb(sqlite_path: Path, mongo_uri: str, mongo_db_name: str) -> bool:
    try:
        from pymongo import ASCENDING, TEXT, MongoClient

        mc = MongoClient(mongo_uri, serverSelectionTimeoutMS=1500)
        mc.admin.command("ping")
    except Exception as exc:
        print(f"[MongoDB] Skipped sync (mongod not running at {mongo_uri}): {exc}")
        return False

    t0 = time.time()
    db = mc[mongo_db_name]
    with sqlite3.connect(sqlite_path) as con:
        kf_rows = con.execute(
            "SELECT row_id, video_name, scene, frame_id, pts_time, image_path, sha256 FROM keyframes ORDER BY row_id"
        ).fetchall()
        asr_rows = con.execute(
            "SELECT seg_id, video_name, frame_id, pts_time, asr_start, asr_end, image_path, audio_path, text, text_fold "
            "FROM asr_segments ORDER BY seg_id"
        ).fetchall()

    if kf_rows:
        db["keyframes"].drop()
        batch = []
        for r in kf_rows:
            batch.append(
                {
                    "row_id": r[0],
                    "video_name": r[1],
                    "scene": r[2],
                    "frame_id": r[3],
                    "pts_time": r[4],
                    "image_path": r[5],
                    "sha256": r[6],
                }
            )
            if len(batch) >= 10000:
                db["keyframes"].insert_many(batch, ordered=False)
                batch.clear()
        if batch:
            db["keyframes"].insert_many(batch, ordered=False)
        db["keyframes"].create_index([("row_id", ASCENDING)], unique=True)
        db["keyframes"].create_index([("video_name", ASCENDING), ("scene", ASCENDING)])
        db["keyframes"].create_index([("sha256", ASCENDING)])

    if asr_rows:
        db["asr_segments"].drop()
        batch = []
        for r in asr_rows:
            batch.append(
                {
                    "seg_id": r[0],
                    "video_name": r[1],
                    "frame_id": r[2],
                    "pts_time": r[3],
                    "asr_start": r[4],
                    "asr_end": r[5],
                    "image_path": r[6],
                    "audio_path": r[7],
                    "text": r[8],
                    "text_fold": r[9],
                }
            )
            if len(batch) >= 10000:
                db["asr_segments"].insert_many(batch, ordered=False)
                batch.clear()
        if batch:
            db["asr_segments"].insert_many(batch, ordered=False)
        db["asr_segments"].create_index([("seg_id", ASCENDING)], unique=True)
        db["asr_segments"].create_index([("video_name", ASCENDING)])
        db["asr_segments"].create_index([("text", TEXT), ("text_fold", TEXT)], default_language="none")

    print(f"[MongoDB] Synced {len(kf_rows):,} keyframes & {len(asr_rows):,} ASR docs in {time.time() - t0:.1f}s")
    return True


def sync_to_elasticsearch(sqlite_path: Path, es_host: str, *, refresh_asr: bool = True) -> bool:
    try:
        from elasticsearch import Elasticsearch
        from elasticsearch.helpers import bulk

        es = Elasticsearch(es_host, request_timeout=15)
        if not es.ping():
            raise RuntimeError("ping returned False")
    except Exception as exc:
        print(f"[Elasticsearch] Skipped sync (ES not running at {es_host}): {exc}")
        return False

    t0 = time.time()
    es_settings = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 0,
            "analysis": {
                "analyzer": {
                    "vi_fold": {
                        "tokenizer": "standard",
                        "filter": ["lowercase", "asciifolding"],
                    }
                }
            },
        }
    }
    kf_map = {
        **es_settings,
        "mappings": {
            "properties": {
                "row_id": {"type": "integer"},
                "video_name": {"type": "keyword"},
                "scene": {"type": "integer"},
                "frame_id": {"type": "integer"},
                "pts_time": {"type": "float"},
                "image_path": {"type": "keyword"},
                "sha256": {"type": "keyword"},
            }
        },
    }
    asr_map = {
        **es_settings,
        "mappings": {
            "properties": {
                "seg_id": {"type": "integer"},
                "video_name": {"type": "keyword"},
                "frame_id": {"type": "integer"},
                "pts_time": {"type": "float"},
                "image_path": {"type": "keyword"},
                "text": {"type": "text", "analyzer": "vi_fold"},
                "text_fold": {"type": "text", "analyzer": "standard"},
            }
        },
    }

    with sqlite3.connect(sqlite_path) as con:
        kf_rows = con.execute(
            "SELECT row_id, video_name, scene, frame_id, pts_time, image_path, sha256 FROM keyframes ORDER BY row_id"
        ).fetchall()
        asr_rows = (
            con.execute(
                "SELECT seg_id, video_name, frame_id, pts_time, image_path, text, text_fold FROM asr_segments ORDER BY seg_id"
            ).fetchall()
            if refresh_asr
            else []
        )

    if kf_rows:
        if es.indices.exists(index="aic_keyframes"):
            es.indices.delete(index="aic_keyframes")
        es.indices.create(index="aic_keyframes", settings=es_settings["settings"], mappings=kf_map["mappings"])
        bulk(
            es,
            (
                {
                    "_index": "aic_keyframes",
                    "_id": str(r[0]),
                    "_source": {
                        "row_id": r[0],
                        "video_name": r[1],
                        "scene": r[2],
                        "frame_id": r[3],
                        "pts_time": r[4],
                        "image_path": r[5],
                        "sha256": r[6],
                    },
                }
                for r in kf_rows
            ),
            chunk_size=5000,
            raise_on_error=False,
        )
        es.indices.refresh(index="aic_keyframes")

    if asr_rows:
        if es.indices.exists(index="aic_asr"):
            es.indices.delete(index="aic_asr")
        es.indices.create(index="aic_asr", settings=es_settings["settings"], mappings=asr_map["mappings"])
        bulk(
            es,
            (
                {
                    "_index": "aic_asr",
                    "_id": str(r[0]),
                    "_source": {
                        "seg_id": r[0],
                        "video_name": r[1],
                        "frame_id": r[2],
                        "pts_time": r[3],
                        "image_path": r[4],
                        "text": r[5],
                        "text_fold": r[6],
                    },
                }
                for r in asr_rows
            ),
            chunk_size=5000,
            raise_on_error=False,
        )
        es.indices.refresh(index="aic_asr")

    print(f"[Elasticsearch] Synced {len(kf_rows):,} keyframes & {len(asr_rows):,} ASR docs in {time.time() - t0:.1f}s")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-dir", type=Path, default=Path("search_db"))
    parser.add_argument("--pe-json", type=Path, default=None, help="Batch 1 embeddings_pe_core.json (1024-d)")
    parser.add_argument("--pe-json-b2", type=Path, default=None, help="Optional Batch 2 embeddings_pe_core.json")
    parser.add_argument("--sig-json", type=Path, default=None, help="Batch 1 embeddings_siglip2.json (768-d)")
    parser.add_argument("--sig-json-b2", type=Path, default=None, help="Optional Batch 2 embeddings_siglip2.json")
    parser.add_argument(
        "--legacy-json",
        type=Path,
        nargs="*",
        default=None,
        help="Optional single-model CLIP/DFN5B JSON(s) if PE-Core/SigLIP2 JSONs are not yet downloaded locally",
    )
    parser.add_argument("--asr-json", type=Path, default=None, help="Path to FinalASR.json (768-d)")
    parser.add_argument("--hash-pkl", type=Path, default=Path("hash_index.pkl"))
    parser.add_argument("--faiss-type", choices=["FLAT", "IVF"], default="FLAT")
    parser.add_argument("--mongo-uri", default=os.environ.get("MONGO_URI", "mongodb://127.0.0.1:27017"))
    parser.add_argument("--mongo-db", default=os.environ.get("MONGO_DB", "aic_search"))
    parser.add_argument("--es-host", default=os.environ.get("ES_HOST", "http://127.0.0.1:9200"))
    parser.add_argument("--sync-external-only", action="store_true")
    args = parser.parse_args()

    db_dir = args.db_dir
    db_dir.mkdir(parents=True, exist_ok=True)
    sqlite_path = db_dir / "metadata.sqlite"

    if args.sync_external_only:
        if not sqlite_path.is_file():
            raise FileNotFoundError(f"No metadata.sqlite found at {sqlite_path}")
        mongo_ok = sync_to_mongodb(sqlite_path, args.mongo_uri, args.mongo_db)
        es_ok = sync_to_elasticsearch(sqlite_path, args.es_host)
        manifest_path = db_dir / "db_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
        manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        manifest["mongodb_synced"] = mongo_ok
        manifest["elasticsearch_synced"] = es_ok
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print("[DONE] External sync manifest:", json.dumps(manifest, indent=2))
        return

    path_to_sha = load_cached_hashes(args.hash_pkl)
    kf_rows: list[tuple[int, str, int, int, float, str, Optional[str]]] = []

    if args.pe_json and args.sig_json:
        pe_list = [args.pe_json] + ([args.pe_json_b2] if args.pe_json_b2 else [])
        sig_list = [args.sig_json] + ([args.sig_json_b2] if args.sig_json_b2 else [])
        kf_rows = ingest_dual_models(pe_list, sig_list, db_dir, path_to_sha, args.faiss_type)
        # Remove obsolete legacy_clip index so RAM & row-alignment stay clean for dual-model mode
        for stale in (db_dir / "legacy_clip_fp16.npy", db_dir / "legacy_clip.faiss"):
            if stale.is_file():
                stale.unlink()
                print(f"[CLEANUP] Removed obsolete {stale.name}")
    elif args.pe_json and not args.sig_json:
        pe_list = [args.pe_json] + ([args.pe_json_b2] if args.pe_json_b2 else [])
        kf_rows = ingest_single_model(pe_list, "pe_core", db_dir, path_to_sha, args.faiss_type)
    elif args.sig_json and not args.pe_json:
        sig_list = [args.sig_json] + ([args.sig_json_b2] if args.sig_json_b2 else [])
        kf_rows = ingest_single_model(sig_list, "siglip2", db_dir, path_to_sha, args.faiss_type)
    elif args.legacy_json:
        kf_rows = ingest_single_model(args.legacy_json, "legacy_clip", db_dir, path_to_sha, args.faiss_type)

    asr_rows = ingest_asr_json(args.asr_json, db_dir) if args.asr_json and args.asr_json.is_file() else []

    if kf_rows or asr_rows:
        write_sqlite_store(sqlite_path, kf_rows, asr_rows)

    mongo_ok = sync_to_mongodb(sqlite_path, args.mongo_uri, args.mongo_db)
    es_ok = sync_to_elasticsearch(sqlite_path, args.es_host, refresh_asr=bool(asr_rows))

    total_kf = len(kf_rows)
    total_asr = len(asr_rows)
    if sqlite_path.is_file():
        with sqlite3.connect(sqlite_path) as con:
            total_kf = int(con.execute("SELECT COUNT(*) FROM keyframes").fetchone()[0])
            total_asr = int(con.execute("SELECT COUNT(*) FROM asr_segments").fetchone()[0])

    manifest = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "keyframes": total_kf,
        "asr_segments": total_asr,
        "pe_core": (db_dir / "pe_core_fp16.npy").is_file(),
        "siglip2": (db_dir / "siglip2_fp16.npy").is_file(),
        "legacy_clip": (db_dir / "legacy_clip_fp16.npy").is_file(),
        "mongodb_synced": mongo_ok,
        "elasticsearch_synced": es_ok,
    }
    (db_dir / "db_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("[DONE] Ingestion manifest:", json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
