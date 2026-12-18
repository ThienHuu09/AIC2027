"""
semantic_split.py
-----------------
Tách dữ liệu từ file JSON (metadata + embedding) thành 2 nơi:

  * Qdrant : CHỈ metadata (video_name, frame_id, pts_time, image_path, faiss_id)
             -> collection không có vector.
  * FAISS  : CHỈ embedding (IndexFlatIP trên vector đã L2-normalize = cosine).

QUY TẮC ĐỒNG BỘ (quan trọng nhất):
    faiss_id  ==  chỉ số dòng (row) trong FAISS  ==  point id (số nguyên) trong Qdrant

Nhờ vậy, từ kết quả FAISS (idx) lấy metadata Qdrant chỉ cần id = idx, và
HASH_INDEX (SHA-256) vẫn build được vì payload giữ nguyên
image_path / video_name / frame_id / pts_time.

Cách chạy:
    # Batch đầu (xóa và tạo mới)
    python semantic_split.py --json C:\\AIC2026\\N0N-L1NERS\\semanticbatch1.json --recreate

    # Batch 2 (nối tiếp, không xóa)
    python semantic_split.py --json C:\\AIC2026\\N0N-L1NERS\\semanticbatch2.json --append

Cài đặt:  pip install faiss-cpu ijson numpy qdrant-client tqdm
"""
import os
import time
import argparse

import ijson
import numpy as np
import faiss
from qdrant_client import QdrantClient
from qdrant_client.http import models
from tqdm import tqdm

# ======================= CẤU HÌNH =======================
QDRANT_HOST = "localhost"
QDRANT_HTTP_PORT = 6333
QDRANT_GRPC_PORT = 6334
USE_GRPC = True

# Đặt tên mới để không đè collection cũ (nhớ sửa IMAGE_COLLECTION_NAME trong servermoi.py)
COLLECTION_NAME = "dfn5b_images_meta"
FAISS_INDEX_PATH = r"C:\AIC2026\N0N-L1NERS\dfn5b_images.faiss"
JSON_FILE_PATH = r"C:\AIC2026\N0N-L1NERS\semanticbatch1.json"

VECTOR_SIZE = 1024
BATCH_SIZE = 2000  # số điểm mỗi lần upsert / add vào FAISS
MAX_RETRIES = 5
# ========================================================


def l2_normalize_batch(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1e-8, norms)
    return (mat / norms).astype(np.float32)


# ---------------------------- Qdrant ----------------------------
def ensure_collection(client: QdrantClient, recreate: bool, append: bool) -> None:
    exists = client.collection_exists(collection_name=COLLECTION_NAME)

    if exists and recreate:
        print(f"[WARN] Xóa collection cũ '{COLLECTION_NAME}'...")
        client.delete_collection(collection_name=COLLECTION_NAME)
        exists = False

    if exists and not append:
        raise SystemExit(
            f"[ERROR] Collection '{COLLECTION_NAME}' đã tồn tại. "
            "Dùng --recreate (làm lại từ đầu) hoặc --append (nối thêm batch)."
        )

    if not exists:
        print(f"[INFO] Tạo collection '{COLLECTION_NAME}' (payload-only, không vector)...")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={},  # không lưu vector trong Qdrant
            on_disk_payload=True,
        )
        ensure_payload_indexes(client)


def ensure_payload_indexes(client: QdrantClient) -> None:
    for field, schema in (
        ("video_name", models.PayloadSchemaType.KEYWORD),
        ("image_path", models.PayloadSchemaType.KEYWORD),
        ("frame_id", models.PayloadSchemaType.INTEGER),
    ):
        try:
            client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=field,
                field_schema=schema,
            )
        except Exception as e:  # đã tồn tại thì bỏ qua
            print(f"[INFO] payload index '{field}': {e}")


def load_existing_keys(client: QdrantClient) -> set:
    """Chế độ --append: lấy các (video_name, frame_id) đã có để không nạp trùng."""
    keys = set()
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=5000,
            offset=offset,
            with_payload=["video_name", "frame_id"],
            with_vectors=False,
        )
        for p in points:
            pl = p.payload or {}
            keys.add((pl.get("video_name"), pl.get("frame_id")))
        if offset is None:
            break
    return keys


def qdrant_count(client: QdrantClient) -> int:
    return client.count(collection_name=COLLECTION_NAME, exact=True).count


# ----------------------------- FAISS ----------------------------
def load_or_create_faiss(append: bool) -> faiss.Index:
    if append:
        if not os.path.isfile(FAISS_INDEX_PATH):
            raise SystemExit(f"[ERROR] --append nhưng chưa có file FAISS: {FAISS_INDEX_PATH}")
        index = faiss.read_index(FAISS_INDEX_PATH)
        if index.d != VECTOR_SIZE:
            raise SystemExit(f"[ERROR] FAISS dim={index.d} khác VECTOR_SIZE={VECTOR_SIZE}")
        print(f"[INFO] Nạp FAISS hiện có: ntotal={index.ntotal}")
        return index
    # IndexFlatIP + vector đã chuẩn hóa L2 => inner product == cosine, tìm chính xác 100%
    return faiss.IndexFlatIP(VECTOR_SIZE)


def save_faiss_atomic(index: faiss.Index) -> None:
    tmp = FAISS_INDEX_PATH + ".tmp"
    faiss.write_index(index, tmp)
    os.replace(tmp, FAISS_INDEX_PATH)


# --------------------------- Đọc JSON ---------------------------
def iter_batches(path: str, seen: set, start_id: int, counters: dict):
    """
    Đọc stream JSON, yield (ids, vectors_np, payloads) theo từng batch.
    faiss_id chỉ cấp cho bản ghi HỢP LỆ, liên tục từ start_id -> không có lỗ hổng.
    """
    next_id = start_id
    ids, vecs, payloads = [], [], []

    with open(path, "rb") as f:
        for item in ijson.items(f, "item", use_float=True):
            emb = item.get("embedding")
            video_name = item.get("video_name")
            frame_id = item.get("frame_id")

            if emb is None or len(emb) != VECTOR_SIZE or video_name is None or frame_id is None:
                counters["skipped"] += 1
                continue

            key = (video_name, frame_id)
            if key in seen:
                counters["dup"] += 1
                continue
            seen.add(key)

            ids.append(next_id)
            vecs.append(emb)
            payloads.append(
                {
                    "faiss_id": next_id,
                    "video_name": video_name,
                    "frame_id": frame_id,
                    "pts_time": item.get("pts_time", 0.0),
                    "image_path": item.get("image_path"),
                }
            )
            next_id += 1
            counters["read"] += 1

            if len(ids) >= BATCH_SIZE:
                yield ids, np.asarray(vecs, dtype=np.float32), payloads
                ids, vecs, payloads = [], [], []

    if ids:
        yield ids, np.asarray(vecs, dtype=np.float32), payloads


def upsert_with_retry(client: QdrantClient, points: list) -> None:
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
            return
        except Exception as e:
            if attempt == MAX_RETRIES:
                raise
            wait = 2 ** attempt
            print(f"[WARN] upsert lỗi ({e}); thử lại sau {wait}s ({attempt}/{MAX_RETRIES})")
            time.sleep(wait)


# ----------------------------- Main -----------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recreate", action="store_true", help="Xóa collection Qdrant + FAISS, làm lại từ đầu")
    parser.add_argument("--append", action="store_true", help="Nối thêm batch mới vào Qdrant + FAISS hiện có")
    parser.add_argument("--json", default=JSON_FILE_PATH, help="File JSON (metadata + embedding)")
    args = parser.parse_args()

    if args.recreate and args.append:
        raise SystemExit("[ERROR] Không dùng --recreate và --append cùng lúc.")
    if not os.path.isfile(args.json):
        raise FileNotFoundError(args.json)

    client = QdrantClient(
        host=QDRANT_HOST,
        port=QDRANT_HTTP_PORT,
        grpc_port=QDRANT_GRPC_PORT,
        prefer_grpc=USE_GRPC,
        timeout=120,
    )

    ensure_collection(client, recreate=args.recreate, append=args.append)
    index = load_or_create_faiss(append=args.append)

    # Kiểm tra đồng bộ trước khi nối thêm
    start_id = index.ntotal
    seen = set()
    if args.append:
        q_count = qdrant_count(client)
        if q_count != start_id:
            raise SystemExit(
                f"[ERROR] Lệch dữ liệu: Qdrant có {q_count} điểm nhưng FAISS có {start_id} vector. "
                "Hãy chạy lại với --recreate."
            )
        seen = load_existing_keys(client)
        print(f"[INFO] Đã có {len(seen)} frame, id tiếp theo = {start_id}")

    counters = {"read": 0, "skipped": 0, "dup": 0}
    t0 = time.time()
    pbar = tqdm(desc="Upload", unit=" điểm")

    for ids, vecs, payloads in iter_batches(args.json, seen, start_id, counters):
        # 1) FAISS: thêm theo đúng thứ tự -> row == id
        index.add(l2_normalize_batch(vecs))
        # 2) Qdrant: id nguyên == row FAISS, không vector
        points = [
            models.PointStruct(id=i, vector={}, payload=pl)
            for i, pl in zip(ids, payloads)
        ]
        upsert_with_retry(client, points)
        pbar.update(len(ids))
    pbar.close()

    # Lưu FAISS (ghi file tạm rồi đổi tên để không hỏng file cũ nếu crash giữa chừng)
    save_faiss_atomic(index)
    print(f"[INFO] Đã lưu FAISS -> {FAISS_INDEX_PATH}")

    # Kiểm tra cuối
    q_count = qdrant_count(client)
    ok = q_count == index.ntotal
    print(
        f"[INFO] Đọc mới {counters['read']}, trùng {counters['dup']}, bỏ {counters['skipped']} "
        f"| Qdrant={q_count} | FAISS={index.ntotal} | {'KHỚP ✅' if ok else 'LỆCH ❌'}"
    )
    if not ok:
        raise SystemExit("[ERROR] Qdrant và FAISS không khớp số lượng!")

    # Kiểm tra mẫu: id cuối cùng phải tồn tại và faiss_id trong payload == id
    last = index.ntotal - 1
    rec = client.retrieve(
        collection_name=COLLECTION_NAME, ids=[0, last], with_payload=True, with_vectors=False
    )
    for r in rec:
        assert r.payload["faiss_id"] == r.id, f"payload.faiss_id != id tại {r.id}"
    print(f"[DONE] {time.time() - t0:.1f}s | ids 0..{last} đồng bộ giữa Qdrant và FAISS")


if __name__ == "__main__":
    main()
