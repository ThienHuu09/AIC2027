# Offline index bundle

`build_offline_index.py` assembles the Kaggle Stage F artifacts into a versioned SQLite/FTS5 bundle and copies the fp16 image matrix. Build into a new, empty output directory; existing bundles are never replaced.

Required inputs:

- `meta_sorted.parquet` with `image_path`, `video_id`, `frame_id`, and `pts_time`, in the same row order as the embedding matrix.
- `images_dfn5b_fp16.npy`, with one fp16 vector per metadata row.

Optional inputs: `hash.parquet`, OCR, caption, story, ASR segment/cover parquet, and ASR embeddings. ASR segments and `asr_emb.npy` must be supplied together; segment IDs must be contiguous from zero so row order cannot drift.

Example:

```powershell
python build_offline_index.py `
  --meta .\kaggle-output\meta_sorted.parquet `
  --image-embeddings .\kaggle-output\images_dfn5b_fp16.npy `
  --hashes .\kaggle-output\hash.parquet `
  --asr-segments .\kaggle-output\asr_segments.parquet `
  --asr-cover .\kaggle-output\asr_cover.parquet `
  --asr-embeddings .\kaggle-output\asr_emb.npy `
  --ocr .\kaggle-output\ocr.parquet `
  --output .\indexes\2026-12-18-v1
```

To run the offline-index server, set `OFFLINE_INDEX_DIR` in `.env` to the output directory, then start `python servermoi.py`. It loads vectors and metadata from SQLite/NumPy, and uses SQLite FTS5 for OCR. Qdrant remains the default when `OFFLINE_INDEX_DIR` is unset. The offline bundle does not require a FAISS index.

The server validates required files, schema version, keyframe count, and matrix row count at startup. Keep older index directories for rollback.
