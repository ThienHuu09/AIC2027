"""Assemble Kaggle indexing artifacts into a portable SQLite + NumPy bundle."""

import argparse
import hashlib
import json
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


SCHEMA = """
PRAGMA foreign_keys=ON;
CREATE TABLE videos(
  video_id TEXT PRIMARY KEY, duration_est REAL,
  is_cctv INTEGER NOT NULL DEFAULT 0, camera_id TEXT
);
CREATE TABLE keyframes(
  kf_id INTEGER PRIMARY KEY, video_id TEXT NOT NULL, shot_id INTEGER,
  frame_id INTEGER, pts_time REAL NOT NULL, image_path TEXT NOT NULL UNIQUE,
  sha256 TEXT, phash_hex TEXT, dup_group INTEGER, story_id INTEGER,
  is_nonmain INTEGER NOT NULL DEFAULT 0,
  FOREIGN KEY(video_id) REFERENCES videos(video_id)
);
CREATE TABLE asr_segments(
  seg_id INTEGER PRIMARY KEY, video_id TEXT NOT NULL, t_start REAL NOT NULL,
  t_end REAL NOT NULL, text TEXT NOT NULL, text_norm TEXT NOT NULL, kf_id INTEGER NOT NULL,
  FOREIGN KEY(video_id) REFERENCES videos(video_id),
  FOREIGN KEY(kf_id) REFERENCES keyframes(kf_id)
);
CREATE TABLE asr_cover(
  seg_id INTEGER NOT NULL, kf_id INTEGER NOT NULL,
  PRIMARY KEY(seg_id, kf_id),
  FOREIGN KEY(seg_id) REFERENCES asr_segments(seg_id),
  FOREIGN KEY(kf_id) REFERENCES keyframes(kf_id)
);
CREATE TABLE ocr(
  kf_id INTEGER PRIMARY KEY, text TEXT NOT NULL, text_norm TEXT NOT NULL,
  FOREIGN KEY(kf_id) REFERENCES keyframes(kf_id)
);
CREATE TABLE captions(
  kf_id INTEGER PRIMARY KEY, text TEXT NOT NULL,
  FOREIGN KEY(kf_id) REFERENCES keyframes(kf_id)
);
CREATE TABLE stories(
  video_id TEXT NOT NULL, story_id INTEGER NOT NULL, t_start REAL NOT NULL,
  t_end REAL NOT NULL, type TEXT, title TEXT,
  PRIMARY KEY(video_id, story_id),
  FOREIGN KEY(video_id) REFERENCES videos(video_id)
);
CREATE INDEX idx_kf_video_time ON keyframes(video_id, pts_time);
CREATE INDEX idx_kf_sha ON keyframes(sha256);
CREATE INDEX idx_kf_phash ON keyframes(phash_hex);
CREATE INDEX idx_kf_dup ON keyframes(dup_group);
CREATE INDEX idx_asr_video ON asr_segments(video_id, t_start);
CREATE INDEX idx_cover_seg ON asr_cover(seg_id);
CREATE INDEX idx_cover_kf ON asr_cover(kf_id);
CREATE VIRTUAL TABLE asr_fts USING fts5(
  text_norm, content='asr_segments', content_rowid='seg_id'
);
CREATE VIRTUAL TABLE ocr_fts USING fts5(
  text_norm, content='ocr', content_rowid='kf_id'
);
CREATE VIRTUAL TABLE cap_fts USING fts5(
  text, content='captions', content_rowid='kf_id'
);
"""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def nullable(value):
    if value is None or pd.isna(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_parquet(path: Path, required: bool = False):
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return None
    return pd.read_parquet(path)


def normalize_path(value) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).replace("\\", "/").strip()


def build(args):
    out_dir = args.output.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    output_paths = [
        out_dir / "index.sqlite", out_dir / "manifest.json", out_dir / "paths.json",
        out_dir / "images_dfn5b_fp16.npy", out_dir / "asr_emb.npy",
    ]
    existing = [path.name for path in output_paths if path.exists()]
    if existing:
        raise FileExistsError(f"output directory already has bundle files: {', '.join(existing)}")
    meta = read_parquet(args.meta, required=True).reset_index(drop=True)
    if meta.empty:
        raise ValueError("metadata contains no keyframes")
    required = {"image_path", "video_id", "frame_id", "pts_time"}
    missing = required - set(meta.columns)
    if missing:
        raise ValueError(f"metadata missing columns: {', '.join(sorted(missing))}")

    meta["image_path"] = meta["image_path"].map(normalize_path)
    if (meta["image_path"] == "").any() or not meta["image_path"].is_unique:
        raise ValueError("image_path must be present and unique")
    if meta["video_id"].isna().any() or meta["frame_id"].isna().any() or meta["pts_time"].isna().any():
        raise ValueError("video_id, frame_id, and pts_time must be present for every keyframe")
    if (meta["pts_time"] < 0).any():
        raise ValueError("pts_time cannot be negative")

    paths = meta["image_path"].tolist()
    if args.paths_json:
        expected = [normalize_path(value) for value in json.loads(args.paths_json.read_text("utf-8"))]
        if paths != expected:
            raise ValueError("metadata order does not match paths.json")
    meta["kf_id"] = np.arange(len(meta), dtype=np.int64)
    path_to_id = dict(zip(paths, meta["kf_id"]))

    image_vectors = args.image_embeddings
    image_matrix = np.load(image_vectors, mmap_mode="r", allow_pickle=False)
    if image_matrix.ndim != 2 or image_matrix.shape[0] != len(meta):
        raise ValueError("image embedding rows must match metadata/paths.json order")
    if image_matrix.dtype != np.float16:
        raise ValueError("image embeddings must be fp16 to match the offline index contract")

    hashes = read_parquet(args.hashes)
    if hashes is not None:
        if "image_path" not in hashes:
            raise ValueError("hash parquet requires image_path")
        hashes["image_path"] = hashes["image_path"].map(normalize_path)
        if hashes["image_path"].duplicated().any():
            raise ValueError("hash parquet contains duplicate image_path values")
        keep = [c for c in ("image_path", "sha256", "phash_hex", "dup_group") if c in hashes]
        overlap = [column for column in keep if column != "image_path" and column in meta]
        if overlap:
            meta = meta.drop(columns=overlap)
        meta = meta.merge(hashes[keep], on="image_path", how="left", validate="one_to_one")

    stories = read_parquet(args.stories)
    if stories is not None:
        needed = {"video_id", "story_id", "t_start", "t_end"}
        if needed - set(stories.columns):
            raise ValueError("story parquet requires video_id, story_id, t_start, t_end")
        valid_stories = stories[stories["t_end"] > stories["t_start"]].copy()
        if len(valid_stories) != len(stories):
            raise ValueError("story intervals must have t_end > t_start")
        meta["story_id"] = None
        meta["is_nonmain"] = 0
        for row in valid_stories.itertuples(index=False):
            mask = (
                (meta["video_id"] == row.video_id)
                & (meta["pts_time"] >= row.t_start)
                & (meta["pts_time"] <= row.t_end)
            )
            meta.loc[mask, "story_id"] = row.story_id
            story_type = getattr(row, "type", None)
            if pd.notna(story_type) and str(story_type).lower() != "main":
                meta.loc[mask, "is_nonmain"] = 1
    else:
        meta["story_id"] = None
        meta["is_nonmain"] = 0

    db_path = out_dir / "index.sqlite"
    con = sqlite3.connect(db_path)
    try:
        con.executescript(SCHEMA)
        with con:
            videos = meta.groupby("video_id", sort=True)["pts_time"].max()
            con.executemany(
                "INSERT INTO videos(video_id, duration_est) VALUES(?, ?)",
                [(str(video), nullable(duration)) for video, duration in videos.items()],
            )
            keyframe_cols = [
                "kf_id", "video_id", "shot_id", "frame_id", "pts_time", "image_path",
                "sha256", "phash_hex", "dup_group", "story_id", "is_nonmain",
            ]
            for column in keyframe_cols:
                if column not in meta:
                    meta[column] = None if column != "is_nonmain" else 0
            con.executemany(
                "INSERT INTO keyframes VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [tuple(nullable(row[c]) for c in keyframe_cols) for row in meta[keyframe_cols].to_dict("records")],
            )

            if stories is not None:
                story_cols = ["video_id", "story_id", "t_start", "t_end", "type", "title"]
                for column in ("type", "title"):
                    if column not in stories:
                        stories[column] = None
                con.executemany(
                    "INSERT INTO stories VALUES(?, ?, ?, ?, ?, ?)",
                    [tuple(nullable(row[c]) for c in story_cols) for row in stories[story_cols].to_dict("records")],
                )

            segments = read_parquet(args.asr_segments)
            if (segments is None) != (args.asr_embeddings is None):
                raise ValueError("provide both --asr-segments and --asr-embeddings, or neither")
            if segments is not None:
                if "nearest_image_path" in segments:
                    segments["kf_id"] = segments["nearest_image_path"].map(
                        lambda value: path_to_id.get(normalize_path(value)) if pd.notna(value) else None
                    )
                required_asr = {"seg_id", "video_id", "t_start", "t_end", "text", "text_norm", "kf_id"}
                if required_asr - set(segments.columns):
                    raise ValueError("ASR parquet is missing required fields")
                segments = segments.sort_values("seg_id").reset_index(drop=True)
                if segments["seg_id"].tolist() != list(range(len(segments))):
                    raise ValueError("ASR seg_id values must be contiguous from zero for embedding alignment")
                if segments[list(required_asr)].isna().any().any():
                    raise ValueError("all ASR segments must map to a keyframe and have valid text/times")
                if (segments["t_end"] <= segments["t_start"]).any():
                    raise ValueError("ASR intervals must have t_end > t_start")
                con.executemany(
                    "INSERT INTO asr_segments VALUES(?, ?, ?, ?, ?, ?, ?)",
                    [tuple(nullable(row[c]) for c in ("seg_id", "video_id", "t_start", "t_end", "text", "text_norm", "kf_id"))
                     for row in segments.to_dict("records")],
                )

                cover = read_parquet(args.asr_cover)
                if cover is not None:
                    if "image_path" in cover:
                        cover["kf_id"] = cover["image_path"].map(
                            lambda value: path_to_id.get(normalize_path(value)) if pd.notna(value) else None
                        )
                    if {"seg_id", "kf_id"} - set(cover.columns):
                        raise ValueError("ASR cover parquet requires seg_id and image_path or kf_id")
                    pairs = cover[["seg_id", "kf_id"]].dropna().drop_duplicates()
                    con.executemany(
                        "INSERT OR IGNORE INTO asr_cover VALUES(?, ?)",
                        [(int(row.seg_id), int(row.kf_id)) for row in pairs.itertuples(index=False)],
                    )

            for parquet, table in ((args.ocr, "ocr"), (args.captions, "captions")):
                frame = read_parquet(parquet)
                if frame is None:
                    continue
                if "kf_id" not in frame:
                    if "image_path" not in frame:
                        raise ValueError(f"{parquet} requires kf_id or image_path")
                    frame["kf_id"] = frame["image_path"].map(
                        lambda value: path_to_id.get(normalize_path(value)) if pd.notna(value) else None
                    )
                frame = frame.dropna(subset=["kf_id", "text"]).drop_duplicates("kf_id")
                if table == "ocr":
                    if "text_norm" not in frame:
                        raise ValueError("OCR parquet requires text_norm")
                    frame = frame.dropna(subset=["text_norm"])
                    records = [(int(row.kf_id), str(row.text), str(row.text_norm)) for row in frame.itertuples()]
                    con.executemany("INSERT INTO ocr VALUES(?, ?, ?)", records)
                else:
                    records = [(int(row.kf_id), str(row.text)) for row in frame.itertuples()]
                    con.executemany("INSERT INTO captions VALUES(?, ?)", records)

        for virtual_table in ("asr_fts", "ocr_fts", "cap_fts"):
            con.execute(f"INSERT INTO {virtual_table}({virtual_table}) VALUES('rebuild')")
        con.execute("ANALYZE")
        con.commit()
        con.execute("VACUUM")
    finally:
        con.close()

    image_target = out_dir / "images_dfn5b_fp16.npy"
    if image_vectors.resolve() != image_target.resolve():
        shutil.copy2(image_vectors, image_target)

    paths_target = out_dir / "paths.json"
    paths_target.write_text(json.dumps(paths, ensure_ascii=False), encoding="utf-8")
    files = {path.name: sha256(path) for path in (db_path, image_target, paths_target)}
    optional_inputs = [args.meta, args.hashes, args.asr_segments, args.asr_cover, args.ocr, args.captions, args.stories, args.asr_embeddings]
    input_files = {path.name: sha256(path) for path in optional_inputs if path and path.exists()}
    if args.asr_embeddings:
        asr = np.load(args.asr_embeddings, mmap_mode="r", allow_pickle=False)
        segment_count = len(segments) if segments is not None else 0
        if asr.ndim != 2 or asr.shape[0] != segment_count:
            raise ValueError("ASR embedding rows must match ordered ASR segments")
        asr_target = out_dir / "asr_emb.npy"
        if args.asr_embeddings.resolve() != asr_target.resolve():
            shutil.copy2(args.asr_embeddings, asr_target)
        files[asr_target.name] = sha256(asr_target)

    manifest = {
        "schema_version": 1,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "keyframes": int(len(meta)),
            "videos": int(meta["video_id"].nunique()),
            "asr_segments": int(len(segments)) if segments is not None else 0,
        },
        "models": {"image": args.image_model, "asr_text": args.asr_model},
        "files": files,
        "inputs": input_files,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest["counts"], ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--meta", type=Path, required=True, help="meta_sorted.parquet")
    parser.add_argument("--image-embeddings", type=Path, required=True, help="images_dfn5b_fp16.npy")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paths-json", type=Path)
    parser.add_argument("--hashes", type=Path)
    parser.add_argument("--asr-segments", type=Path)
    parser.add_argument("--asr-cover", type=Path)
    parser.add_argument("--asr-embeddings", type=Path)
    parser.add_argument("--ocr", type=Path)
    parser.add_argument("--captions", type=Path)
    parser.add_argument("--stories", type=Path)
    parser.add_argument("--image-model", default="hf-hub:apple/DFN5B-CLIP-ViT-H-14")
    parser.add_argument("--asr-model", default="google/embeddinggemma-300m")
    args = parser.parse_args()
    build(args)


if __name__ == "__main__":
    main()
