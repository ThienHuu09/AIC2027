# So sánh truy xuất trên CPU

Chương trình `compare_retrieval_cpu.py` đọc ba JSON keyframe, mã hóa truy vấn bằng text encoder tương ứng và trả top 50 theo cosine cho từng model. Các file ảnh phải được tạo bằng đúng checkpoint mặc định của chương trình.

Cài các thư viện trong môi trường Python có PyTorch CPU phù hợp với máy.

```bash
pip install numpy torch pillow ijson open_clip_torch transformers
pip install git+https://github.com/facebookresearch/perception_models.git
```

Lần đầu cần kết nối để tải checkpoint. Các lần sau có thể dùng cache model đã tải. Bộ nhớ cần đủ cho model, đặc biệt DFN5B.

Tạo `queries.json` với một chuỗi cho mỗi truy vấn, khoảng 50 chuỗi tùy ý.

```json
["a person opening a door", "a red car on a street"]
```

Chạy từ thư mục chứa script.

```bash
python compare_retrieval_cpu.py \
  --dfn5b embeddings_dfn5b.json \
  --pe-core embeddings_pe_core.json \
  --siglip embeddings_siglip.json \
  --queries queries.json \
  --top-k 50 \
  --output retrieval_results.json
```

Kết quả là mảng JSON. Mỗi phần tử có `query` và `models`, chứa danh sách keyframe theo điểm giảm dần cho từng model. Mỗi kết quả có `id`, `video_name`, `frame_id`, `pts_time`, `image_path` và `score`.

Script kiểm tra metadata và thứ tự keyframe giữa ba file. Vector ảnh được đọc theo từng khối để giảm RAM. Có thể điều chỉnh `--block-size` nếu thiếu RAM. Để tính Recall@50 thực tế cần nhãn keyframe/video đúng cho từng query.
