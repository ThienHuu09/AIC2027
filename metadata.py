import os
import time
import uuid
import argparse
import ijson
from qdrant_client import QdrantClient
from qdrant_client.http import models
from tqdm import tqdm

QDRANT_HOST = "localhost"
QDRANT_HTTP_PORT = 6333
QDRANT_GRPC_PORT = 6334
USE_GRPC = True

COLLECTION_NAME = "dfn5b_faiss"
JSON_FILE_PATH = r"C:\AIC2026\N0N-L1NERS\semanticbatch1.json"

# ⚡ Qdrant giờ CHỈ lưu METADATA — embedding thật (1024 chiều) không còn nạp
# vào đây nữa, chuyển hẳn sang FAISS (xem build_faiss_from_json.py). Vẫn giữ
# REAL_EMBEDDING_DIM để validate JSON đầu vào (phát hiện bản ghi hỏng/thiếu
# embedding) trước khi bỏ qua trường đó.
REAL_EMBEDDING_DIM = 1024
# Vector giả, siêu nhỏ, chỉ để thoả schema Qdrant (Qdrant bắt buộc mỗi
# collection phải có vectors_config) — không dùng để search, không tốn RAM
# đáng kể (2 float/điểm thay vì 1024 float/điểm -> giảm ~512 lần dung lượng
# vector trong Qdrant).
QDRANT_DUMMY_VECTOR_SIZE = 2
DUMMY_VECTOR = [0.0, 0.0]

BATCH_SIZE = 2000
PARALLEL = max(4, min(8, os.cpu_count() or 4))
MAX_RETRIES = 5
INDEXING_OFF = 1_000_000
INDEXING_ON = 20_000


def stable_point_id(video_name, frame_id) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{video_name}:{frame_id}"))


def ensure_collection(client: QdrantClient, recreate: bool):
    exists = client.collection_exists(collection_name=COLLECTION_NAME)

    if exists and recreate:
        print(f"[WARN] Xóa collection cũ '{COLLECTION_NAME}'...")
        client.delete_collection(collection_name=COLLECTION_NAME)
        exists = False

    if not exists:
        print(
            f"[INFO] Tạo collection '{COLLECTION_NAME}' — METADATA-ONLY "
            f"(vector giả {QDRANT_DUMMY_VECTOR_SIZE} chiều, không dùng để "
            "search, embedding thật nằm bên FAISS)..."
        )
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=QDRANT_DUMMY_VECTOR_SIZE,
                distance=models.Distance.COSINE,
                on_disk=True,
            ),
            # Không cần HNSW mạnh nữa vì không search vector qua Qdrant —
            # để indexing_threshold cao vĩnh viễn, khỏi tốn công build index
            # cho vector giả vô nghĩa.
            optimizers_config=models.OptimizersConfigDiff(
                indexing_threshold=INDEXING_OFF,
            ),
            on_disk_payload=True,
        )
    else:
        print(f"[INFO] Dùng lại collection '{COLLECTION_NAME}' (upsert theo id video+frame).")


def wait_points(client: QdrantClient, expected: int, stable_rounds: int = 8):
    last = -1
    same = 0
    while True:
        info = client.get_collection(collection_name=COLLECTION_NAME)
        count = info.points_count or 0
        print(f"[WAIT] points={count}/{expected}")
        if expected > 0 and count >= expected:
            return info
        if count == last:
            same += 1
            if same >= stable_rounds:
                print(f"[WARN] Số điểm không tăng nữa ({count}/{expected}).")
                return info
        else:
            same = 0
            last = count
        time.sleep(2)


def ensure_payload_index(client: QdrantClient):
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="video_name",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    # Index trên row_id -> tra cứu nhanh (O(log n) thay vì scroll/filter
    # tuyến tính) khi server nhận top-k id từ FAISS và cần lấy metadata
    # tương ứng từ Qdrant.
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="row_id",
        field_schema=models.PayloadSchemaType.INTEGER,
    )


def iter_points_from_json(path: str, counters: dict):
    """Đọc JSON gốc (có cả 'embedding' 1024 chiều) nhưng CHỈ lấy metadata ra
    để nạp Qdrant — embedding bị bỏ qua hoàn toàn ở đây (đã có
    build_faiss_from_json.py lo riêng phần đó, đọc CÙNG file JSON này).

    Quan trọng: lưu lại field 'row_id' = item['id'] gốc trong JSON — đây là
    khoá nối duy nhất với FAISS (FAISS dùng IndexIDMap với đúng id này, xem
    build_faiss_from_json.py), để tra "vector top-k trả về id X" ngược lại
    đúng video_name/frame_id/image_path trong Qdrant mà không phụ thuộc thứ
    tự đọc file của 2 script có giống nhau hay không.
    """
    seen_ids = set()
    with open(path, "rb") as f:
        for item in ijson.items(f, "item", use_float=True):
            embedding = item.get("embedding")
            if embedding is None or len(embedding) != REAL_EMBEDDING_DIM:
                counters["skipped"] += 1
                continue

            video_name = item.get("video_name")
            frame_id = item.get("frame_id")
            row_id = item.get("id")
            if video_name is None or frame_id is None or row_id is None:
                counters["skipped"] += 1
                continue

            pid = stable_point_id(video_name, frame_id)
            counters["read"] += 1
            if pid in seen_ids:
                counters["dup"] += 1
            else:
                seen_ids.add(pid)
            counters["unique"] = len(seen_ids)

            yield models.PointStruct(
                id=pid,
                vector=DUMMY_VECTOR,  # KHÔNG lưu embedding thật nữa
                payload={
                    "row_id": int(row_id),  # khoá nối với FAISS
                    "video_name": video_name,
                    "frame_id": frame_id,
                    "pts_time": item.get("pts_time", 0.0),
                    "image_path": item.get("image_path"),
                },
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recreate", action="store_true", help="Xóa collection cũ rồi tạo lại")
    parser.add_argument("--json", default=JSON_FILE_PATH, help="File JSON embedding")
    args = parser.parse_args()

    if not os.path.isfile(args.json):
        raise FileNotFoundError(args.json)

    client = QdrantClient(
        host=QDRANT_HOST,
        port=QDRANT_HTTP_PORT,
        grpc_port=QDRANT_GRPC_PORT,
        prefer_grpc=USE_GRPC,
        timeout=120,
    )

    ensure_collection(client, recreate=args.recreate)

    counters = {"read": 0, "skipped": 0, "dup": 0, "unique": 0}
    points_gen = iter_points_from_json(args.json, counters)

    def progress_wrapped_gen():
        pbar = tqdm(desc="Upload DFN5B", unit=" điểm")
        for p in points_gen:
            pbar.update(1)
            yield p
        pbar.close()

    t0 = time.time()
    client.upload_points(
        collection_name=COLLECTION_NAME,
        points=progress_wrapped_gen(),
        batch_size=BATCH_SIZE,
        parallel=PARALLEL,
        max_retries=MAX_RETRIES,
        wait=False,
    )

    uploaded = counters["unique"] or counters["read"]
    print(
        f"[INFO] Đọc {counters['read']} bản ghi, unique={counters['unique']}, "
        f"trùng id={counters['dup']}, bỏ {counters['skipped']}. Chờ Qdrant nhận hết..."
    )
    wait_points(client, uploaded)
    ensure_payload_index(client)

    info = client.get_collection(collection_name=COLLECTION_NAME)
    print(
        f"[DONE] {time.time() - t0:.1f}s | points={info.points_count} "
        f"| status={info.status}"
    )
    print(
        "[NOTE] Collection này CHỈ chứa metadata (không có embedding thật) "
        "— nhớ chạy thêm build_faiss_from_json.py trên CÙNG file JSON để "
        "có phần vector dùng cho search."
    )


if __name__ == "__main__":
    main()