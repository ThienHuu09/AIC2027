# OFFLINE INDEX cho Kaggle

Hướng dẫn này tạo một bundle index offline, đóng bundle thành ZIP để đưa vào
Kaggle Input, rồi cấu hình `servermoi.py` đọc bundle đó. Kaggle chỉ dùng để
chuẩn bị/đóng gói dữ liệu hoặc chạy notebook thử nghiệm; web server thường
được chạy ở máy triển khai có thể truy cập file Input đã tải xuống.

## Đưa file code `kaggle_known_item_embed.py` thành Kaggle Dataset bằng lệnh

Quy trình này đăng chính file code lên Kaggle thành một Dataset riêng; notebook
có thể tải code bằng Kaggle CLI, không cần chọn **Add Input**. Kaggle không có
lệnh `write` để publish file trực tiếp: `%%writefile` ghi file và metadata ở
`/kaggle/working`, sau đó `kaggle datasets create` mới upload chúng.

### A. Chuẩn bị thông tin đăng nhập Kaggle

Tạo API token trong Kaggle Account settings. Trong Notebook, lưu token/username
qua **Add-ons → Secrets** với tên `KAGGLE_API_TOKEN` và `KAGGLE_USERNAME`.
Không ghi token trực tiếp vào notebook hay dataset.

```python
from kaggle_secrets import UserSecretsClient
import os

secrets = UserSecretsClient()
os.environ["KAGGLE_API_TOKEN"] = secrets.get_secret("KAGGLE_API_TOKEN")
os.environ["KAGGLE_USERNAME"] = secrets.get_secret("KAGGLE_USERNAME")
```

Kaggle CLI hiện hành chấp nhận API token qua biến `KAGGLE_API_TOKEN`. Cài CLI:

```python
!pip -q install -U kaggle
```

### B. Tạo thư mục Dataset và viết metadata

Thay `your-kaggle-username` bằng username của bạn. Dataset để private mặc định;
chỉ thêm `--public` khi bạn muốn công khai code.

```python
from pathlib import Path

CODE_DATASET_DIR = Path("/kaggle/working/known-item-embed-code")
CODE_DATASET_DIR.mkdir(parents=True, exist_ok=True)
```

Tải file code đã push lên GitHub vào thư mục Dataset:

```python
import urllib.request

code_url = (
    "https://raw.githubusercontent.com/ThienHuu09/AIC2027/main/"
    "kaggle_known_item_embed.py"
)
urllib.request.urlretrieve(code_url, CODE_DATASET_DIR / "kaggle_known_item_embed.py")
```

Dùng cell magic `%%writefile` để tạo metadata Kaggle:

```python
%%writefile /kaggle/working/known-item-embed-code/dataset-metadata.json
{
  "title": "AIC Known Item Embedding Code",
  "id": "your-kaggle-username/aic-known-item-embed-code",
  "licenses": [{"name": "CC0-1.0"}]
}
```

Đảm bảo username trong `id` đã được thay. Tạo Dataset bằng CLI:

```python
!kaggle datasets create -p /kaggle/working/known-item-embed-code
```

Kaggle CLI upload file và metadata để tạo Dataset mới; lệnh này yêu cầu API
credentials đã cấu hình. Tài liệu chính thức: [create Dataset bằng Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/tutorials.md).

### C. Dùng code trong notebook mà không Add Input

Dataset code sau khi tạo có ID `your-kaggle-username/aic-known-item-embed-code`.
Tải và giải nén bằng CLI vào thư mục làm việc notebook:

```python
!mkdir -p /kaggle/working/known-item-embed-code-input
!kaggle datasets download \
  -d your-kaggle-username/aic-known-item-embed-code \
  -p /kaggle/working/known-item-embed-code-input \
  --unzip
```

Chạy file đã tải (cùng notebook hiện tại hoặc notebook khác):

```python
!python /kaggle/working/known-item-embed-code-input/kaggle_known_item_embed.py \
  --map-dir "/kaggle/input/datasets/thinhunguyn/aic2026/map-keyframes" \
  --keyframes-dir "/kaggle/input/datasets/thinhunguyn/aic2026/dataset_webp - Copy (keyframes)" \
  --model dfn5b \
  --output /kaggle/working/known_item_embeddings.json
```

Nếu code thay đổi, tải phiên bản mới vào thư mục Dataset rồi chạy
`kaggle datasets version -p /kaggle/working/known-item-embed-code -m "Update embedding script"`.
Để dùng code trong lần chạy notebook sau, lệnh download ở trên tải phiên bản
mới nhất. Nếu bạn muốn Kaggle hiển thị dataset như một dependency gắn sẵn của
notebook trong giao diện, Kaggle vẫn yêu cầu **Add Input**; CLI download chỉ
đưa file vào `/kaggle/working` cho phiên chạy hiện tại.

## Luồng dữ liệu

```text
Kaggle artifacts (Parquet + NumPy)
        │
        ▼
build_offline_index.py
        │  SQLite + FTS5, NumPy vectors, paths, manifest
        ▼
offline-index/ folder
        │
        ▼
package_kaggle_input.py
        │
        ▼
offline-index-kaggle.zip  ── upload as a Kaggle Dataset ──► Kaggle Input
```

Bundle này không chứa ảnh keyframe, không chứa Qdrant database và không cần
FAISS. `image_path` là metadata dùng để tìm/tua tới keyframe trong ứng dụng.

## 1. Chuẩn bị artifacts đầu vào

Tất cả artifacts phải cùng một thứ tự keyframe. File `meta_sorted.parquet`
định nghĩa thứ tự chuẩn; mỗi row phải khớp với row vector cùng vị trí trong
`images_dfn5b_fp16.npy`.

Bắt buộc:

| File | Nội dung |
| --- | --- |
| `meta_sorted.parquet` | Cột `image_path`, `video_id`, `frame_id`, `pts_time`; mỗi đường dẫn duy nhất |
| `images_dfn5b_fp16.npy` | Ma trận `[số keyframe, số chiều]`, dtype `float16`; row khớp metadata |

Tùy chọn:

| Tham số | Cột / định dạng chính |
| --- | --- |
| `--hashes` | Parquet có `image_path` và tùy chọn `sha256`, `phash_hex`, `dup_group` |
| `--ocr` | `kf_id` hoặc `image_path`, cùng `text` và tùy chọn `text_norm` |
| `--captions` | `kf_id` hoặc `image_path`, cùng `text` |
| `--stories` | `video_id`, `story_id`, `t_start`, `t_end`; tùy chọn `type`, `title` |
| `--asr-segments` | `seg_id`, `video_id`, `t_start`, `t_end`, `text`, `text_norm`, `kf_id`; hoặc `nearest_image_path` để ánh xạ `kf_id` |
| `--asr-cover` | `seg_id` cùng `kf_id` hoặc `image_path` |
| `--asr-embeddings` | `asr_emb.npy`, row theo `seg_id` liên tục từ 0 |

ASR segments và embeddings phải được cung cấp cùng nhau. Nếu không dùng ASR,
bỏ cả `--asr-segments`, `--asr-cover`, và `--asr-embeddings`.

## 2. Tạo bundle SQLite/NumPy

Cài dependencies nếu môi trường chưa có:

```bash
pip install numpy pandas pyarrow
```

Ví dụ khi artifacts nằm trong `/kaggle/working/aic-artifacts`:

```bash
python build_offline_index.py \
  --meta /kaggle/working/aic-artifacts/meta_sorted.parquet \
  --image-embeddings /kaggle/working/aic-artifacts/images_dfn5b_fp16.npy \
  --hashes /kaggle/working/aic-artifacts/hash.parquet \
  --ocr /kaggle/working/aic-artifacts/ocr.parquet \
  --captions /kaggle/working/aic-artifacts/captions.parquet \
  --stories /kaggle/working/aic-artifacts/stories.parquet \
  --asr-segments /kaggle/working/aic-artifacts/asr_segments.parquet \
  --asr-cover /kaggle/working/aic-artifacts/asr_cover.parquet \
  --asr-embeddings /kaggle/working/aic-artifacts/asr_emb.npy \
  --output /kaggle/working/offline-index
```

Chỉ truyền các tùy chọn có file thực tế. Nếu có `paths.json` chuẩn cần đối
chiếu thứ tự, truyền thêm `--paths-json /path/to/paths.json`.

Bundle đầu ra gồm:

- `index.sqlite`: metadata keyframes/video, ASR, OCR, captions, story intervals,
  index FTS5 và các chỉ mục SQLite.
- `images_dfn5b_fp16.npy`: vectors ảnh fp16 theo đúng thứ tự `kf_id`.
- `asr_emb.npy`: vectors ASR nếu đã cung cấp.
- `paths.json`: danh sách image paths theo thứ tự vector.
- `manifest.json`: schema version, counts, checksum và thông tin bundle.

Builder kiểm tra số row, dtype, tính duy nhất của đường dẫn, ASR alignment và
không ghi đè bundle đã tồn tại. Hãy dùng thư mục output mới cho mỗi phiên bản.

## 3. Đóng thành file để upload làm Kaggle Input

Tạo ZIP từ bundle. ZIP dùng `ZIP_STORED` (không nén lại ma trận) để tránh tốn
thời gian và giữ nguyên dữ liệu NumPy lớn:

```bash
python package_kaggle_input.py \
  /kaggle/working/offline-index \
  /kaggle/working/offline-index-kaggle.zip
```

Script xác minh các file bắt buộc và checksum theo manifest trước khi đóng gói.
Nếu bundle có `asr_emb.npy`, file này cũng được đưa vào ZIP.

Tải `offline-index-kaggle.zip` từ Kaggle Notebook Output hoặc tải về máy, sau đó:

1. Mở Kaggle **Datasets** và tạo dataset mới, ví dụ `aic2026-offline-index`.
2. Upload file ZIP và tạo dataset version.
3. Trong Notebook đích, chọn **Add Input** và đính kèm dataset vừa tạo.
4. Kaggle mount dataset dưới `/kaggle/input/<dataset-slug>/`.
5. Dùng `OFFLINE_INDEX_DIR` trỏ tới thư mục `offline-index` sau khi giải nén.

Ví dụ giải nén trong notebook:

```python
from pathlib import Path
from zipfile import ZipFile

archive = Path("/kaggle/input/aic2026-offline-index/offline-index-kaggle.zip")
target = Path("/kaggle/working/offline-index")
target.mkdir(parents=True, exist_ok=True)
with ZipFile(archive) as zf:
    zf.extractall(target)

OFFLINE_INDEX_DIR = target / "offline-index"
print(sorted(p.name for p in OFFLINE_INDEX_DIR.iterdir()))
```

Kaggle Input được mount read-only. Giữ bundle trong Input; nếu server cần ghi
cache/log thì cấu hình các file ghi được sang `/kaggle/working`.

## 4. Chạy offline-index server

Trong `.env` đặt đường dẫn tới thư mục đã giải nén:

```dotenv
OFFLINE_INDEX_DIR=/kaggle/working/offline-index/offline-index
```

Hoặc trong notebook trước khi import/chạy server:

```python
import os
os.environ["OFFLINE_INDEX_DIR"] = str(OFFLINE_INDEX_DIR)
```

Sau đó khởi chạy:

```bash
python servermoi.py
```

Khi `OFFLINE_INDEX_DIR` được đặt, `servermoi.py` đọc SQLite/NumPy và dùng
SQLite FTS5 cho OCR. Khi biến này rỗng, server quay về chế độ Qdrant cũ.
Bundle offline không cần FAISS index.

Lưu ý: Kaggle Notebook phù hợp để tạo và thử bundle. Để host web app ổn định,
hệ thống triển khai phải có bundle trên đĩa, cài dependencies của
`requirements.txt`, và cấu hình CORS/API token theo môi trường. Nếu chỉ cần
lưu trữ bundle làm Kaggle Input, không cần chạy server ở Kaggle.

## Cấu hình API và bảo mật

- `ADMIN_TOKEN` bảo vệ endpoint `/api/admin/reload-index`; nếu không cấu hình,
  endpoint reload bị tắt.
- `CORS_ORIGINS` nhận danh sách origin được phép, phân cách bằng dấu phẩy.
- Không upload `.env`, key Gemini, video gốc hoặc dữ liệu bí mật vào Kaggle
  Dataset public.
- Kaggle Input là read-only; tạo phiên bản dataset mới để cập nhật index, và
  giữ phiên bản trước để rollback.
