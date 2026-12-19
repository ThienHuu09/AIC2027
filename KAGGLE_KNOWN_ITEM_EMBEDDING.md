# Kaggle Known Item Search embeddings

`kaggle_known_item_embed.py` joins AIC map-keyframes CSVs to extracted images,
embeds them on CUDA, and writes the JSON rows used by Known Item Search. It
does not upload to Qdrant.

## Kaggle inputs

Attach both datasets to the notebook:

- Keyframes: the Kaggle input folder named `dataset_webp - Copy (keyframes)`.
- Map metadata: the folder containing `L21_V001.csv`, `L21_V002.csv`, etc.

Add `kaggle_known_item_embed.py` to the notebook as a Kaggle code input, or
upload it to `/kaggle/working/kaggle_known_item_embed.py` before running the
commands below.

The default keyframe path is the one supplied in the task. If Kaggle sanitizes
spaces or punctuation in the mounted folder name, pass the actual path with
`--keyframes-dir`. Pass the mounted map CSV folder with `--map-dir`.

Each map CSV needs these columns:

- `n`: one-based image filename suffix. `n=1` joins to `001.webp`; `n=30` to
  `030.webp`.
- `frame_idx`: written to JSON as `frame_id`.
- `pts_time`: written to JSON as `pts_time` for seeking in the source video.
- `fps` is allowed and ignored.

Image extensions `.webp`, `.jpg`, `.jpeg`, `.png`, and `.bmp` are recognized.
The folder layout is `<keyframes-dir>/<video_name>/<n padded to 3 digits>.<ext>`.

## Choose an encoder

Enable **GPU T4 x2** in Kaggle Notebook settings and enable Internet so the
checkpoint can download. Both DFN5B and PE-Core produce 1024-dimensional image
features with the model choices below. The script uses `DataParallel` when two
CUDA devices are visible and L2-normalizes each vector for cosine retrieval.

Run this install cell for DFN5B:

```python
!pip install -q open_clip_torch
```

Then run:

```python
!python /kaggle/working/kaggle_known_item_embed.py \
  --map-dir "/kaggle/input/datasets/thinhunguyn/aic2026/map-keyframes" \
  --keyframes-dir "/kaggle/input/datasets/thinhunguyn/aic2026/dataset_webp - Copy (keyframes)" \
  --model dfn5b \
  --batch-size 32 \
  --output /kaggle/working/known_item_embeddings_dfn5b.json
```

For PE-Core B/16 (224px, 1024 dimensions), install the official implementation
and select the model:

```python
!pip install -q git+https://github.com/facebookresearch/perception_models.git
!python /kaggle/working/kaggle_known_item_embed.py \
  --map-dir "/kaggle/input/datasets/thinhunguyn/aic2026/map-keyframes" \
  --keyframes-dir "/kaggle/input/datasets/thinhunguyn/aic2026/dataset_webp - Copy (keyframes)" \
  --model pe_core \
  --pe-config PE-Core-B16-224 \
  --batch-size 32 \
  --output /kaggle/working/known_item_embeddings_pe_core.json
```

SigLIP is also available with `--model siglip`; the default checkpoint is
`google/siglip2-base-patch16-224`. Install `transformers` first if Kaggle does
not already provide it. SigLIP checkpoints can return a different vector
dimension; the script records the actual dimension in its log. Keep vectors
from different model spaces in separate JSONs and compare retrieval results
or fuse their rankings downstream. Do not concatenate or average embeddings
from separately trained models as if they shared one vector space.

## Output format

The output is a streaming-written JSON array. `id` is a zero-based sequence
number in sorted CSV/row order; `frame_id` preserves `frame_idx`; `image_path`
is relative to the keyframes root; `embedding` is the normalized model vector.

```json
{
  "id": 0,
  "video_name": "L21_V001",
  "frame_id": 0,
  "pts_time": 0.0,
  "image_path": "L21_V001/001.webp",
  "embedding": [0.0123, -0.0456]
}
```

The vector in this abbreviated example is shortened for readability. DFN5B
and PE-Core B/16 each write 1024 values. Missing folders or images stop the run
by default; use `--skip-missing` to continue and report skipped entries. The
script refuses to replace an existing output unless `--overwrite` is set.

The DFN5B loader follows the [Apple DFN5B model card](https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14). PE-Core loading and its 1024-dimensional B/16 configuration follow Meta's [official model guide](https://github.com/facebookresearch/perception_models/blob/main/apps/pe/README.md).
