"""Retrieve top keyframes for text queries using three matching CPU encoders."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def load_text_encoder(name):
    if name == "dfn5b":
        import open_clip

        model, _, _ = open_clip.create_model_and_transforms(
            "hf-hub:apple/DFN5B-CLIP-ViT-H-14", device="cpu"
        )
        tokenizer = open_clip.get_tokenizer("hf-hub:apple/DFN5B-CLIP-ViT-H-14")
        model.eval()
        return lambda texts: model.encode_text(tokenizer(texts))
    if name == "pe_core":
        import core.vision_encoder.pe as pe
        import core.vision_encoder.transforms as transforms

        model = pe.CLIP.from_config("PE-Core-B16-224", pretrained=True).cpu().eval()
        tokenizer = transforms.get_text_tokenizer(model.context_length)
        return lambda texts: model.encode_text(tokenizer(texts))
    from transformers import AutoModel, AutoProcessor

    checkpoint = "google/siglip2-base-patch16-224"
    model = AutoModel.from_pretrained(checkpoint).cpu().eval()
    processor = AutoProcessor.from_pretrained(checkpoint)

    def encode(texts):
        tokens = processor(text=texts, padding="max_length", return_tensors="pt")
        return model.get_text_features(**tokens)

    return encode


def rows(path):
    # Stream large JSON arrays instead of loading all image vectors into RAM.
    import ijson

    with path.open("rb") as stream:
        yield from ijson.items(stream, "item", use_float=True)


def identity(row):
    return (row["id"], row["video_name"], row["frame_id"],
            row["pts_time"], row["image_path"])


def search(path, queries, encoder, top_k, block_size):
    with torch.inference_mode():
        vectors = encoder(queries)
        if not isinstance(vectors, torch.Tensor):
            vectors = vectors.pooler_output
        query_vectors = F.normalize(vectors.float(), dim=-1).cpu().numpy()
    best_scores = [np.empty(0, dtype=np.float32) for _ in queries]
    best_keys = [[] for _ in queries]
    block, keys = [], []

    def consume():
        if not block:
            return
        matrix = np.asarray(block, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != query_vectors.shape[1]:
            raise ValueError(f"Image/text dimension mismatch in {path}")
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
        scores = matrix @ query_vectors.T
        for q in range(len(queries)):
            candidates = np.concatenate((best_scores[q], scores[:, q]))
            candidate_keys = best_keys[q] + keys
            n = min(top_k, len(candidates))
            idx = np.argsort(-candidates, kind="stable")[:n]
            best_scores[q] = candidates[idx]
            best_keys[q] = [candidate_keys[i] for i in idx]
        block.clear()
        keys.clear()

    for row in rows(path):
        keys.append(identity(row))
        block.append(row["embedding"])
        if len(block) >= block_size:
            consume()
    consume()
    return [
        [{"id": key[0], "video_name": key[1], "frame_id": key[2],
          "pts_time": key[3], "image_path": key[4], "score": float(score)}
         for key, score in zip(keys_for_query, scores)]
        for keys_for_query, scores in zip(best_keys, best_scores)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dfn5b", "pe_core", "siglip"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--queries", type=Path, required=True, help="JSON array of text queries")
    parser.add_argument("--output", type=Path, default=Path("retrieval_results.json"))
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--block-size", type=int, default=4096)
    args = parser.parse_args()
    if args.top_k < 1 or args.block_size < 1:
        parser.error("top-k and block-size must be positive")
    queries = json.loads(args.queries.read_text(encoding="utf-8"))
    if not isinstance(queries, list) or not queries or not all(
        isinstance(q, str) and q.strip() for q in queries
    ):
        parser.error("queries must be a nonempty JSON array of strings")

    # Verify identical row order and metadata across the three exports.
    import hashlib
    reference = None
    paths = {"dfn5b": args.dfn5b, "pe_core": args.pe_core, "siglip": args.siglip}
    for path in paths.values():
        digest = hashlib.sha256()
        count = 0
        for row in rows(path):
            digest.update(json.dumps(identity(row), ensure_ascii=False).encode("utf-8"))
            count += 1
        signature = (count, digest.digest())
        if not count or (reference is not None and signature != reference):
            raise ValueError(f"Empty or misaligned keyframes: {path}")
        reference = signature

    results = [{"query": q, "models": {}} for q in queries]
    for name, path in paths.items():
        encoder = load_text_encoder(name)
        hits = search(path, queries, encoder, args.top_k, args.block_size)
        for result, model_hits in zip(results, hits):
            result["models"][name] = model_hits
        del encoder
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
