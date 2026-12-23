# AIC — KIS và TRAKE với PE-Core + SigLIP2

## Notebook đã lưu

- [Batch 2 Offline Embedding](notebooks/batch2-embedding-ipynb.ipynb) — bản tải từ Kaggle, tạo embedding và metadata cho Batch 2.
- [Notebook embedding Batch 1](notebooks/notebook191159c461.ipynb) — notebook gọi script embedding từ GitHub cho Batch 1.

Hai file được lưu nguyên bản. Notebook Batch 2 còn đoạn cấu hình KIS/TRAKE thừa ở Cell 3. Thay Cell 3 theo mục 3 trước khi chạy. Worker nguyên bản cũng chưa bỏ qua ảnh hỏng. Xem hướng dẫn xử lý ảnh lỗi ở mục 3. Notebook Batch 1 cần `kaggle_known_item_embed.py` và các Kaggle Input tương ứng.

## 1. Mục tiêu

Xây dựng hệ thống truy xuất keyframe từ mô tả văn bản, phục vụ Known Item Search (KIS) và truy xuất chuỗi sự kiện (TRAKE). Mỗi truy vấn trả tối đa 50 ứng viên. Ưu tiên chạy trên CPU khi thi, dùng Kaggle T4 x2 để tạo embedding và thử nghiệm ngoại tuyến.

Tài liệu này tổng hợp trạng thái theo các notebook và trao đổi hiện có. Kết quả thí nghiệm mới chưa được xác minh bằng một lần chạy hoàn chỉnh.

## 2. Dữ liệu và định danh

### Batch 1

- Keyframes: `/kaggle/input/datasets/thinhunguyn/aic2026/dataset_webp - Copy`
- Map: `/kaggle/input/datasets/thinhunguyn/map-keyframes26/map-keyframes`
- Khoảng 177.321 keyframe trong lần chạy trước.
- PE-Core: `/kaggle/input/notebooks/thinhunguyn/notebook191159c461/embeddings_pe_core.json`
- SigLIP2: `/kaggle/input/notebooks/thinhunguyn/notebook191159c461/embeddings_siglip2.json`
- DFN5B dùng cho so sánh cũ, không bắt buộc cho fusion hai model hiện tại.

### Batch 2

- Keyframes: `/kaggle/input/datasets/thinhunguyn/huubatch2/keyframes`
- Map: `/kaggle/input/datasets/thinhunguyn/mapkeyframeb2/map-keyframes`
- Notebook `batch2-embedding-ipynb.ipynb` tạo embedding độc lập và metadata.
- Bật Batch 2 trong notebook tìm kiếm bằng `USE_BATCH2 = True` sau khi nhập đúng đường dẫn output đã lưu. Khi `False`, chỉ dùng Batch 1.
- Không giả định ID của hai batch không trùng. Dùng khóa `(video_name, scene)` hoặc đường dẫn ảnh chuẩn hóa, kiểm tra trùng giữa hai batch trước khi nối. Nếu xuất ID mới, tái lập cùng thứ tự cho cả hai model và manifest.

### Ánh xạ

Map CSV gồm `n`, `pts_time`, `fps`, `frame_idx`. `n` là số ảnh trong tên file, ví dụ `L21_V001/001.webp`. `frame_idx` là chỉ số frame video gốc, có thể bằng 0 khi `n=1`. `pts_time` tính bằng giây để tua video. Tên ảnh dùng định dạng ít nhất ba chữ số như `001`, `030`. Không dùng `n` thay `frame_idx`.

JSON embedding mỗi dòng logic gồm `id`, `video_name`, `frame_id`, `pts_time`, `image_path`, `embedding`. File hiện dùng mảng JSON; shard trung gian là JSONL. PE-Core B16 thường 1024 chiều, SigLIP2 base 768 chiều. Đọc chiều thực tế từ file. Không cộng vector hai model khác chiều. Fusion điểm thực hiện sau khi mã hóa text bằng đúng encoder tương ứng.

## 3. Tạo embedding Batch 2

1. Bật GPU T4 x2 và Internet trong Kaggle. Cài thư viện theo Cell 1. Cài `perception_models` với `--no-deps` có thể báo xung đột phụ thuộc. Kiểm tra import và chạy một ảnh trước khi chạy dài.
2. Cell 3 chỉ cấu hình `KEYFRAMES`, `MAPS`, `OUTPUT`, tên model, `BATCH_SIZE`, `SHARD_SIZE`. Không đưa `ORIGINAL_ROOT`, `PE_PATH`, `SIG_PATH` của notebook tìm kiếm vào đây.
3. Cell 5 đọc map, quét ảnh và nối theo video và số ảnh. Kiểm tra metadata thiếu và khóa trùng. Tạo `RUN` theo chữ ký manifest và cấu hình để có thể tiếp tục shard.
4. Cell 7 ghi worker Python. Mỗi worker giữ một model trên một GPU riêng. Tránh `DataParallel` với PE-Core vì bộ đệm RoPE từng gây lỗi `NoneType.to` trên GPU thứ hai.
5. Cell 8 chạy hai tiến trình độc lập, lần lượt cho PE-Core rồi SigLIP2. Theo dõi log từng GPU. Mỗi shard ghi tạm rồi đổi tên để tránh coi file đang ghi là hoàn chỉnh.
6. Cell 10 ghép shard thành `embeddings_pe_core.json` và `embeddings_siglip2.json`. Cell 11 kiểm tra số lượng, chiều và metadata. Lưu Version/output để dùng làm Kaggle Input.

### Ảnh hỏng

Đã gặp `PIL.UnidentifiedImageError` ở `M04_V006/235.webp` và `M04_V007/267.webp`. Worker gốc dừng khi gặp ảnh lỗi. Dùng worker có xử lý ngoại lệ khi mở ảnh, ghi ID và đường dẫn lỗi theo shard. Nếu một model bỏ ảnh thì khi xuất cuối cùng loại hợp của danh sách lỗi khỏi cả hai model. Ghép theo ID gốc, kiểm tra thứ tự và tái đánh số chung nếu cần. Lưu `skipped_frames.csv` để kiểm tra. Không bỏ qua lỗi model/GPU như lỗi ảnh. Chỉ tái sử dụng shard khi cùng manifest, model và cấu hình. Chạy lại từ đầu bằng Run All để phát hiện biến thiếu khi Save Version.

## 4. Bộ testcase

```
testcase/
├── data_train/
│   ├── index.csv
│   ├── kis.csv
│   └── trake.csv
└── data_test/
    ├── index.csv
    ├── kis.csv
    └── trake.csv
```

Root hiện dùng `/kaggle/input/datasets/thinhunguyn/testcase-twothousand/testcase`. `index.csv` ánh xạ video, scene, image_path. `kis.csv` có query, video, scene, answer_scenes. `trake.csv` có query, event_1 đến event_4, scene từng sự kiện và answer_scenes_1 đến answer_scenes_4. Kiểm tra tên cột thực tế và kiểu dữ liệu trước khi chạy. Có thể phân tích danh sách scene bằng `ast.literal_eval` nếu CSV lưu danh sách Python.

KIS đúng khi video đúng và scene thuộc tập chấp nhận, thường ±3 theo số keyframe. Đánh giá exact và tolerant riêng. TRAKE cần đủ bốn sự kiện đúng video, đúng thứ tự thời gian và scene được chấp nhận. Nếu dùng `frame_id` hoặc thời gian để tính khoảng cách, không đồng nhất chúng với số scene.

## 5. Pipeline tìm kiếm

1. Đọc manifest và hai file embedding theo cùng khóa. Kiểm tra số lượng, thứ tự, vector hữu hạn, chiều và chuẩn L2. Xử lý keyframe bị bỏ do ảnh hỏng.
2. Dùng đúng checkpoint và preprocessing cho text encoder của mỗi model. KIS mã hóa query. TRAKE mã hóa từng event và có thể thêm query toàn câu chuyện.
3. Tính cosine giữa text và image trong từng không gian. Chuẩn hóa điểm theo truy vấn trên corpus hoặc tập ứng viên đã cố định. Ghi rõ phạm vi chuẩn hóa để so sánh công bằng.
4. Fusion điểm `s = w_pe * z_pe + w_sig * z_sig`, với `w_pe + w_sig = 1`. Z-score dùng trung bình và độ lệch chuẩn theo tập ứng viên cho từng query. RRF là đối chứng dựa trên thứ hạng, cần ghi hằng số và cách xử lý top không xuất hiện.
5. KIS trả top 50 keyframe. TRAKE tìm chuỗi theo video và thứ tự thời gian, sau đó xếp hạng chuỗi hoặc video theo định nghĩa metric đã chọn. Ghi rõ `seq@50` đếm chuỗi hay video và số ứng viên cắt trước khi tìm chuỗi.

## 6. Các phương pháp đã thử

- KIS: PE-Core, SigLIP2, DFN5B, Z-score fusion, RRF; có thử PE + SigLIP với nhiều trọng số.
- TRAKE: MeanMax, MinMax, WholeQuery, Span final. Các biến thể dùng ràng buộc thứ tự, giới hạn span và hệ số phạt thời gian lambda. Cần đọc đúng công thức trong worker của từng notebook để tái lập.
- Có thử tìm trọng số và lambda trên hai GPU. Một lần tìm 1.000 cấu hình, sau đó có nhu cầu mở rộng 100.000 cấu hình. Tăng số cấu hình không bảo đảm cải thiện trên test.

### Kết quả cũ tham khảo

Ở lần chạy 15 query TRAKE, PE-Core MeanMax lambda 0,003 đạt tolerant seq@1 53,33% và seq@50 93,33%. SigLIP2 MeanMax đạt seq@1 60% ở một số cấu hình. Đây là mẫu nhỏ, chỉ dùng để định hướng. Ở một lần holdout 19 query khác, PE 50% + Sig 50%, lambda 0,003 đạt seq@1 36,842% và seq@50 47,368%. Các lần chạy khác corpus hoặc split không so trực tiếp được.

## 7. Kế hoạch thí nghiệm tiếp theo

### A. Kiểm tra dữ liệu trước

- So sánh Batch 1 và Batch 1+2 trên cùng test, ghi số video và frame, số ảnh lỗi, số query có đáp án tồn tại.
- Kiểm tra recall của bước lấy ứng viên trước khi tối ưu TRAKE. Nếu frame đúng không vào top ứng viên, tìm lambda sẽ không sửa được lỗi đó.
- Kiểm tra không trùng video hoặc mô tả giữa train và test nếu mục tiêu là đánh giá khái quát hóa. Đóng băng test trước khi chọn hệ số.

### B. KIS

- Chạy từng model, Z-score 50/50, RRF và weighted Z-score.
- Tìm trọng số PE trong [0,1] trên train/dev. Sig bằng 1 trừ PE. Có thể thử 100.000 điểm ngẫu nhiên hoặc nhiễu quanh nghiệm tốt, nhưng với hai model chỉ có một bậc tự do và nhiều trọng số cho cùng thứ hạng.
- Tối ưu theo Hit@1 hoặc MRR@10 trên dev, theo dõi Hit@5, Hit@10, Hit@50. Báo cáo exact/tolerant trên test một lần.
- Đo candidate recall khi corpus mở rộng. Nếu cần rerank, chỉ dùng nhãn train/dev để chọn cấu hình.

### C. TRAKE

- So sánh MeanMax, MinMax, WholeQuery và Span final trên cùng dữ liệu, cùng tập ứng viên và điều kiện thời gian.
- Tìm trọng số PE/Sig và lambda trên dev. Chọn rõ đơn vị lambda theo giây và định nghĩa phạt. Khoảng tìm kiếm ban đầu có thể quanh 0,002–0,004 nếu đúng công thức cũ, sau đó mở rộng khi nghiệm nằm biên.
- Kiểm tra tác động của giới hạn span, số ứng viên mỗi video và thứ tự nghiêm ngặt. Thử dynamic programming hoặc beam search với cùng ngân sách ứng viên.
- Báo cáo seq@1/5/10/20/50, exact và tolerant, cùng thời gian và VRAM. Kiểm tra quy ước kết quả khi không tìm được chuỗi hợp lệ.

### D. Tìm 100.000 cấu hình

- Chia cấu hình thành hai nhóm trên hai GPU, lưu seed, trọng số, lambda, query IDs và phiên bản corpus. Batch nhỏ để tránh hết VRAM. Tái sử dụng ma trận similarity thay vì encode lại.
- Lưu kết quả từng nhóm và log. Xác nhận worker tồn tại trước khi khởi chạy. Dùng `sys.executable`, `CUDA_VISIBLE_DEVICES` và kiểm tra exit code.
- Chọn cấu hình theo metric đã định trước trên dev. So với baseline trên holdout độc lập, kèm số query đúng và khoảng tin cậy bootstrap theo video nếu đủ dữ liệu. Không tìm tiếp trên holdout.

### E. Sinh testcase

- Có thể dùng Qwen3-VL-4B-Instruct để sinh mô tả từ ảnh, chia hai GPU bằng hai worker. Xác minh checkpoint và hướng dẫn sử dụng trước khi chạy.
- Đặt `USE_BATCH2` độc lập với lựa chọn sinh testcase. Chọn số KIS/TRAKE train và test theo ngân sách. Cho phép cùng video khác scene trong một split, tách video giữa các split nếu cần đánh giá trên video chưa thấy.
- TRAKE lấy bốn scene có thứ tự trong cùng video. Sinh mô tả từ ảnh thật, kiểm tra tính phù hợp và lưu nhãn nguồn. Kiểm tra trùng và thủ công một mẫu. Tránh dùng mô tả tự sinh làm bằng chứng duy nhất về độ đúng.
- Lưu CSV tương thích với pipeline, báo cáo số case thực tế và lỗi. Có thể dùng Gemini API nếu được cấu hình, giữ khóa trong Secrets.

## 8. Triển khai và tài nguyên

Máy CPU 12 GB RAM nên đo riêng bộ nhớ model text, vector và cache. Chỉ nạp PE-Core + SigLIP2 khi dùng fusion hai model. Đọc theo khối hoặc dùng NumPy memmap/FAISS CPU để tránh nạp toàn bộ JSON thành đối tượng Python. Kiểm tra tốc độ encode query và truy xuất top 50 trên máy đích. Có thể chạy hai encoder tuần tự nếu thiếu RAM.

Lưu output gồm cấu hình, manifest, embedding, bảng metric, xếp hạng từng query, biểu đồ, log và danh sách frame lỗi. Đóng ZIP sau khi xác minh file tồn tại. Không đưa API key vào ZIP.

## 9. Lỗi thường gặp

- `NameError: ORIGINAL_ROOT`: code KIS/TRAKE bị dán vào Cell 3 của notebook embedding. Xóa phần thừa và chạy đúng cell cấu hình Batch 2.
- `NameError: frame_record`: định nghĩa hàm trước cell xuất kết quả, chạy từ đầu.
- `FileNotFoundError` worker: chạy cell `%%writefile` trước launcher, kiểm tra đường dẫn trong cùng phiên.
- `UnidentifiedImageError`: bỏ ảnh lỗi có ghi log, đồng bộ danh sách bỏ qua giữa hai model.
- PE-Core `NoneType.to`: dùng một tiến trình mỗi GPU, tránh nhân bản module RoPE bằng DataParallel.
- Gemini trả list thay vì dict: kiểm tra schema phản hồi và xử lý đúng cấu trúc trước khi gọi `.get`.
- Kaggle Save Version chạy kernel mới. Không dựa vào biến còn trong phiên tương tác. Kiểm tra Run All và lưu output sau khi hoàn thành.

## 10. Checklist kết quả

- [ ] Hai embedding Batch 2 hoàn chỉnh và đồng bộ metadata.
- [ ] Đường dẫn Batch 2 được nhập đúng khi bật cờ.
- [ ] KIS và TRAKE có kết quả baseline và fusion trên cùng split.
- [ ] Chọn hệ số trên dev, đánh giá độc lập trên test.
- [ ] Báo cáo exact/tolerant, số query, thời gian và bộ nhớ.
- [ ] Xuất ZIP chứa bảng, biểu đồ, cấu hình và log.
