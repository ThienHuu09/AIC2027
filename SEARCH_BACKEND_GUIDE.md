# Hướng dẫn Triển khai Backend & Database Mới (PE-Core + SigLIP2 + TraKE + DRES)

Hệ thống đã loại bỏ hoàn toàn phụ thuộc vào Qdrant và chuyển sang kiến trúc **Hybrid Search Database 2 tầng** tối ưu cho thi đấu AIC trên máy CPU 12 GB RAM:

1. **Tầng Dense Vector (`FAISS` + `fp16` Memory-Mapped NumPy trong `search_db/`)**:
   - Hỗ trợ đồng thời **PE-Core (`PE-Core-B16-224`, 1024 chiều)** + **SigLIP2 (`google/siglip2-base-patch16-224`, 768 chiều)** + **ASR EmbeddingGemma (`google/embeddinggemma-300m`, 768 chiều)** (kèm slot dự phòng `legacy_clip` cho DFN5B khi chưa tải 2 file JSON mới từ Kaggle về máy).
   - Lưu ma trận `float16` mmap nên 400.000 keyframe của cả 2 model chỉ chiếm **~1.4 GB RAM**, thời gian tìm kiếm `< 15 ms`/truy vấn trên CPU.
2. **Tầng Document & Full-Text BM25 (`Elasticsearch` / `MongoDB` / `SQLite FTS5`)**:
   - Tự động kết nối **Elasticsearch** (`ES_HOST=http://127.0.0.1:9200`) hoặc **MongoDB** (`MONGO_URI=mongodb://127.0.0.1:27017`, database `aic_search`) cho tìm kiếm toàn văn BM25 tiếng Việt (có bỏ dấu `asciifolding`) trên **ASR + OCR + Metadata + SHA-256 hash**.
   - Luôn duy trì song song kho nhúng **SQLite WAL + FTS5 BM25** (`search_db/metadata.sqlite`) để chạy tức thì không cần Docker và tự động failover nếu daemon ngoài khởi động lại.

---

## 1. Nạp 2 File Embedding (`PE-Core` + `SigLIP2`) và `FinalASR` vào Database

Chạy bằng Python 3.11 đã cài sẵn đầy đủ `torch`, `faiss-cpu`, `transformers`, `perception_models`, `pymongo`, `elasticsearch`:

```powershell
# Nạp PE-Core (1024-d) + SigLIP2 (768-d) Batch 1 + ASR:
& "C:\Users\XPS 15 9570\AppData\Local\Programs\Python\Python311\python.exe" ingest_embeddings_db.py `
  --db-dir C:\AIC2026\N0N-L1NERS\search_db `
  --pe-json C:\path\to\embeddings_pe_core.json `
  --sig-json C:\path\to\embeddings_siglip2.json `
  --asr-json C:\AIC2026\FinalASR.json `
  --hash-pkl C:\AIC2026\N0N-L1NERS\hash_index.pkl
```

Nếu có cả **Batch 1 + Batch 2** cho 2 model (script tự động khử trùng theo khóa `(video_name, scene)` và kiểm tra khớp thứ tự 1-1 giữa PE-Core và SigLIP2):

```powershell
& "C:\Users\XPS 15 9570\AppData\Local\Programs\Python\Python311\python.exe" ingest_embeddings_db.py `
  --db-dir C:\AIC2026\N0N-L1NERS\search_db `
  --pe-json C:\path\to\b1_embeddings_pe_core.json `
  --pe-json-b2 C:\path\to\b2_embeddings_pe_core.json `
  --sig-json C:\path\to\b1_embeddings_siglip2.json `
  --sig-json-b2 C:\path\to\b2_embeddings_siglip2.json `
  --asr-json C:\AIC2026\FinalASR.json
```

Nếu bật `mongod` (`27017`) hoặc `elasticsearch` (`9200`) sau khi đã tạo `search_db`, chỉ cần đồng bộ thẳng từ `metadata.sqlite` trong vài giây (không cần đọc lại JSON):

```powershell
& "C:\Users\XPS 15 9570\AppData\Local\Programs\Python\Python311\python.exe" ingest_embeddings_db.py --sync-external-only
```

---

## 2. Cấu hình `.env` và Khởi chạy Backend + UI Mới

Tạo file `.env` tại `C:\AIC2026\N0N-L1NERS\.env` (đã chặn trong `.gitignore`, không đẩy lên Git):

```dotenv
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
DB_BACKEND=auto
MONGO_URI=mongodb://127.0.0.1:27017
ES_HOST=http://127.0.0.1:9200
```

Khởi chạy server:

```powershell
& "C:\Users\XPS 15 9570\AppData\Local\Programs\Python\Python311\python.exe" servermoi.py
```

Mở trình duyệt tại: **`http://127.0.0.1:8000`**

---

## 3. Các Phương pháp Truy xuất & Fusion Đã Tích hợp Trực tiếp trên Thanh Công cụ UI

Từ kết quả thực nghiệm `selected_search.json` (`E4 DP 70/30`) và `pe_sig_fusion_results.zip`:
- **Fusion**:
  - `MinMax (E4 70/30)` *(mặc định)*: chuẩn hóa Min-Max theo từng query cho mỗi model rồi trộn tuyến tính $w_{\text{PE}} = 0.70, w_{\text{SIG}} = 0.30$.
  - `Z-Score`: chuẩn hóa Z-score theo query.
  - `Hybrid (MinMax+RRF)`: kết hợp $\beta \cdot \text{MinMax} + (1 - \beta) \cdot \text{RRF}$.
  - `RRF (κ=60)`, `PE-Core Only`, `SigLIP2 Only`.
- **TRAKE**:
  - `DP Exact` *(mặc định, $\lambda = 0.003\text{ s}^{-1}$, $\text{max\_span} = 300\text{ s}$)* và `Beam Fast` (`< 0.05s`/query).
  - Hàm gộp sự kiện `MeanMax / Span` ($\frac{1}{m}\sum s(e_i, f_i)$), `MinMax` ($\min_i s(e_i, f_i)$), và trộn vector ngữ cảnh chung `Ctx` (`WholeQuery`, tránh tràn 64–77 token).
- **Rocchio Không gian Kép (`🎯 Rocchio`)**: Cập nhật phản hồi `D+` / `D−` độc lập trong không gian PE-Core (1024-d) và SigLIP2 (768-d) trước khi fusion.
