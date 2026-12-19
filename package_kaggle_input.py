"""Package an offline index bundle as a Kaggle-uploadable ZIP archive."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


REQUIRED = ("index.sqlite", "manifest.json", "paths.json", "images_dfn5b_fp16.npy")
OPTIONAL = ("asr_emb.npy",)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path, help="built offline-index folder")
    parser.add_argument("output", type=Path, help="ZIP file to upload as a Kaggle Dataset")
    args = parser.parse_args()

    root = args.bundle.resolve()
    output = args.output.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Bundle folder not found: {root}")
    missing = [name for name in REQUIRED if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Bundle is missing required files: {', '.join(missing)}")

    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    checksums = manifest.get("files", {})
    files = list(REQUIRED)
    files.extend(name for name in OPTIONAL if (root / name).is_file())
    for name in files:
        expected = checksums.get(name)
        if expected and sha256(root / name) != expected:
            raise ValueError(f"Checksum does not match manifest for {name}")

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {output}")
    try:
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for name in files:
                archive.write(root / name, arcname=f"offline-index/{name}")
    except Exception:
        output.unlink(missing_ok=True)
        raise

    print(f"Kaggle Input archive: {output}")
    print(f"Included: {', '.join(files)}")
    print(f"Size: {output.stat().st_size / (1024 ** 3):.2f} GiB")


if __name__ == "__main__":
    main()
