"""Build a Known Item Search image-embedding JSON from AIC keyframes.

Each output row follows the frontend/server metadata contract:
id, video_name, frame_id, pts_time, image_path, embedding.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset


DEFAULT_KEYFRAMES = Path(
    "/kaggle/input/datasets/thinhunguyn/aic2026/"
    "dataset_webp - Copy (keyframes)"
)
DEFAULT_MAP_DIR = Path("/kaggle/input/datasets/thinhunguyn/aic2026/map-keyframes")
IMAGE_EXTENSIONS = (".webp", ".jpg", ".jpeg", ".png", ".bmp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed AIC keyframes for Known Item Search (no Qdrant)."
    )
    parser.add_argument("--map-dir", type=Path, default=DEFAULT_MAP_DIR)
    parser.add_argument("--keyframes-dir", type=Path, default=DEFAULT_KEYFRAMES)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("/kaggle/working/known_item_embeddings.json"),
    )
    parser.add_argument(
        "--model", choices=("dfn5b", "pe_core", "siglip"), default="dfn5b"
    )
    parser.add_argument("--pe-config", default="PE-Core-B16-224")
    parser.add_argument("--siglip-model", default="google/siglip2-base-patch16-224")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--skip-missing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def as_int(value: str, *, column: str, csv_path: Path, line: int) -> int:
    try:
        number = float(value)
        if not number.is_integer():
            raise ValueError
        return int(number)
    except (TypeError, ValueError):
        raise ValueError(
            f"{csv_path}:{line}: '{column}' must be an integer, got {value!r}"
        ) from None


def load_records(map_dir: Path, keyframes_dir: Path, skip_missing: bool):
    csv_files = sorted(map_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No map-keyframes CSV files found under {map_dir}")

    records = []
    missing = []
    seen_video_n = set()
    for csv_path in csv_files:
        video_name = csv_path.stem
        video_dir = keyframes_dir / video_name
        if not video_dir.is_dir():
            matches = [p for p in keyframes_dir.rglob(video_name) if p.is_dir()]
            if len(matches) == 1:
                video_dir = matches[0]
            else:
                missing.append(f"{video_name}: keyframe folder not found")
                continue

        images_by_stem = {}
        for image_path in video_dir.iterdir():
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                images_by_stem.setdefault(image_path.stem, image_path)

        with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames:
                raise ValueError(f"CSV has no header: {csv_path}")
            headers = {name.strip().lower(): name for name in reader.fieldnames}
            required = {"n", "pts_time", "frame_idx"}
            absent = required - headers.keys()
            if absent:
                raise ValueError(
                    f"{csv_path}: missing required columns {sorted(absent)}; "
                    f"found {reader.fieldnames}"
                )

            for line_no, row in enumerate(reader, start=2):
                n = as_int(row[headers["n"]], column="n", csv_path=csv_path, line=line_no)
                frame_id = as_int(
                    row[headers["frame_idx"]],
                    column="frame_idx",
                    csv_path=csv_path,
                    line=line_no,
                )
                try:
                    pts_time = float(row[headers["pts_time"]])
                except (TypeError, ValueError):
                    raise ValueError(
                        f"{csv_path}:{line_no}: invalid pts_time "
                        f"{row[headers['pts_time']]!r}"
                    ) from None
                if n < 0 or frame_id < 0 or pts_time < 0:
                    raise ValueError(f"{csv_path}:{line_no}: negative keyframe metadata")

                identity = (video_name, n)
                if identity in seen_video_n:
                    raise ValueError(f"Duplicate n={n} in map-keyframes for {video_name}")
                seen_video_n.add(identity)

                stem = f"{n:03d}"
                image_path = images_by_stem.get(stem)
                if image_path is None:
                    missing.append(f"{video_name}/{stem}: image not found")
                    continue
                try:
                    relative_path = image_path.relative_to(keyframes_dir).as_posix()
                except ValueError:
                    relative_path = f"{video_name}/{image_path.name}"
                records.append(
                    {
                        "video_name": video_name,
                        "frame_id": frame_id,
                        "pts_time": pts_time,
                        "image_path": relative_path,
                        "_image_file": str(image_path),
                    }
                )

    if missing and not skip_missing:
        examples = "\n".join(f"  - {item}" for item in missing[:20])
        raise FileNotFoundError(
            f"Found {len(missing)} missing keyframe folders/images. "
            f"First entries:\n{examples}\nUse --skip-missing to continue."
        )
    if missing:
        print(f"Skipping {len(missing)} missing folders/images.", file=sys.stderr)
    if not records:
        raise ValueError("No valid keyframes found after joining map CSVs to images")
    return records


class ImageRows(Dataset):
    def __init__(self, records, preprocess: Callable):
        self.records = records
        self.preprocess = preprocess

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        try:
            with Image.open(record["_image_file"]) as image:
                tensor = self.preprocess(image.convert("RGB"))
        except Exception as exc:
            raise RuntimeError(
                f"Could not read keyframe {record['image_path']}: {exc}"
            ) from exc
        return index, tensor


class ImageFeatureModel(nn.Module):
    def __init__(self, model, model_type: str):
        super().__init__()
        self.model = model
        self.model_type = model_type

    def forward(self, images):
        if self.model_type == "siglip":
            return self.model.get_image_features(pixel_values=images)
        return self.model.encode_image(images)


def load_encoder(args):
    if args.model == "dfn5b":
        try:
            import open_clip
        except ImportError as exc:
            raise RuntimeError(
                "DFN5B requires open_clip_torch. In Kaggle run: "
                "!pip install -q open_clip_torch"
            ) from exc
        model, _, preprocess = open_clip.create_model_and_transforms(
            "hf-hub:apple/DFN5B-CLIP-ViT-H-14"
        )
    elif args.model == "pe_core":
        try:
            import core.vision_encoder.pe as pe
            import core.vision_encoder.transforms as pe_transforms
        except ImportError as exc:
            raise RuntimeError(
                "PE-Core requires Meta's perception_models. In Kaggle run: "
                "!pip install -q git+https://github.com/facebookresearch/perception_models.git"
            ) from exc
        model = pe.CLIP.from_config(args.pe_config, pretrained=True)
        preprocess = pe_transforms.get_image_transform(model.image_size)
    else:
        try:
            from transformers import AutoModel, AutoProcessor
        except ImportError as exc:
            raise RuntimeError(
                "SigLIP requires transformers. In Kaggle run: "
                "!pip install -q transformers"
            ) from exc
        processor = AutoProcessor.from_pretrained(args.siglip_model)
        model = AutoModel.from_pretrained(args.siglip_model)

        def preprocess(image):
            return processor(images=image, return_tensors="pt")["pixel_values"][0]

    model.eval()
    wrapped = ImageFeatureModel(model, args.model)
    if torch.cuda.device_count() > 1:
        print(f"Using DataParallel on {torch.cuda.device_count()} GPUs")
        wrapped = nn.DataParallel(wrapped)
    wrapped = wrapped.to("cuda")
    return wrapped, preprocess


def write_json(records, model, preprocess, args):
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {args.output}. Use --overwrite to replace it."
        )

    dataset = ImageRows(records, preprocess)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(0, args.num_workers),
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    temp_path = args.output.with_name(args.output.name + ".tmp")
    count = 0
    dimension = None
    try:
        with temp_path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("[\n")
            with torch.inference_mode():
                for batch_indices, images in loader:
                    images = images.to("cuda", non_blocking=True)
                    with torch.autocast("cuda", dtype=torch.float16):
                        features = model(images)
                    if hasattr(features, "pooler_output"):
                        features = features.pooler_output
                    if isinstance(features, (tuple, list)):
                        features = features[0]
                    features = F.normalize(features.float(), p=2, dim=-1)
                    if features.ndim != 2:
                        raise ValueError(
                            f"Expected [batch, dim] features, got {tuple(features.shape)}"
                        )
                    if dimension is None:
                        dimension = int(features.shape[1])
                        if args.model in ("dfn5b", "pe_core") and dimension != 1024:
                            raise ValueError(
                                f"{args.model} should return 1024 dimensions, "
                                f"but returned {dimension}"
                            )
                        print(f"Embedding dimension: {dimension}")

                    vectors = features.cpu().tolist()
                    for index, vector in zip(batch_indices.tolist(), vectors):
                        source = records[index]
                        row = {
                            "id": count,
                            "video_name": source["video_name"],
                            "frame_id": source["frame_id"],
                            "pts_time": source["pts_time"],
                            "image_path": source["image_path"],
                            "embedding": [round(float(value), 7) for value in vector],
                        }
                        if count:
                            stream.write(",\n")
                        stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                        count += 1
                        if count % 1000 == 0:
                            print(f"Embedded {count:,}/{len(records):,} keyframes")
            stream.write("\n]\n")
        os.replace(temp_path, args.output)
    except Exception:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    print(
        f"Wrote {count:,} rows ({dimension} dimensions) to {args.output}; "
        f"image vectors are L2-normalized."
    )


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle GPU is not enabled. Select GPU T4 x2 in Notebook settings.")
    if not args.map_dir.is_dir():
        raise FileNotFoundError(f"Map-keyframes folder does not exist: {args.map_dir}")
    if not args.keyframes_dir.is_dir():
        raise FileNotFoundError(f"Keyframes folder does not exist: {args.keyframes_dir}")
    print(f"CUDA devices: {torch.cuda.device_count()}")
    print(f"Reading map CSVs from: {args.map_dir}")
    print(f"Reading keyframes from: {args.keyframes_dir}")
    records = load_records(args.map_dir, args.keyframes_dir, args.skip_missing)
    print(f"Joined {len(records):,} keyframes")
    model, preprocess = load_encoder(args)
    write_json(records, model, preprocess, args)


if __name__ == "__main__":
    main()
