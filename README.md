# Document Chat with Retrieval-Augmented Generation (RAG)

Hệ thống hỏi-đáp trên bộ sưu tập tài liệu PDF sử dụng kiến trúc **Retrieval-Augmented Generation (RAG)** kết hợp **Dense Embedding Retrieval** (Baseline) và **Cross-Encoder Reranking** (Main Model) với mô hình ngôn ngữ mở (**Open LLM**).

* **Đề tài:** Project 3 — Document Chat with Retrieval-Augmented Generation (Team 27)
* **Sinh viên thực hiện:** Phạm Ngô Văn Khiêm (MSSV: 29211355729)

---

## 1. Kiến trúc Hệ thống & Mô hình

* **PDF Parser & Chunking ([`src/ingest.py`](src/ingest.py)):** `PyMuPDF` (`pymupdf`) trích xuất văn bản theo từng trang, làm sạch ngắt dòng (`-\n`) và chia đoạn kích thước `250 words` với độ gối đầu `overlap = 50 words` (tổng cộng **476 chunks** từ **16 bài báo PDF**).
* **Embedding Retrieval — Baseline ([`src/retriever.py`](src/retriever.py)):** `BAAI/bge-small-en-v1.5` (384 chiều, chuẩn hóa L2) lưu trữ trên **FAISS** (`IndexFlatIP` tương đương Cosine Similarity). Khi tắt Reranker (`use_reranker=False`), hệ thống lấy trực tiếp Top-$k$ từ FAISS.
* **Cross-Encoder Reranker — Main Model ([`src/retriever.py`](src/retriever.py)):** `cross-encoder/ms-marco-MiniLM-L6-v2` lấy Top-20 ứng viên (`initial_k=20`) từ FAISS rồi chấm điểm tương tác chéo từng cặp `(query, passage)` để chọn lại Top-$k$ đoạn văn chính xác nhất (`use_reranker=True`).
* **Open LLM Generator ([`src/generator.py`](src/generator.py)):** `Qwen/Qwen2.5-1.5B-Instruct` sinh câu trả lời súc tích (`do_sample=False`, `max_new_tokens=180`) chỉ dựa trên Top-$k$ ngữ cảnh được cấp, kèm metadata nguồn (`source`, `page`, `snippet`) để giao diện hiển thị trích dẫn và có cơ chế từ chối nếu ngữ cảnh không đủ thông tin.
* **Hallucination Evaluator ([`eval/evaluate.py`](eval/evaluate.py)):** `cross-encoder/nli-deberta-v3-small` kiểm tra tính suy diễn trung thực (Entailment) theo từng chunk trong Top-3 ngữ cảnh mà LLM đã đọc.
* **Chat UI ([`app.py`](app.py) & [`web/`](web/)):** Xây dựng bằng giao diện HTML/CSS/JS hiện đại kết hợp backend `Starlette` + `Uvicorn`, hỗ trợ chuyển đổi ngôn ngữ (`Tiếng Việt` / `English`), chế độ Sáng/Tối, bật/tắt Reranker trực tiếp (so sánh Baseline vs Main Model), điều chỉnh `Top-k` (`1–5`), tải thêm PDF mới trong phiên chạy, mở xem file PDF và hiển thị khung **Nguồn trích dẫn** (tên file PDF, số trang, điểm số và nội dung đoạn văn).

---

## 2. Bộ Dữ liệu & Phân chia Train / Validation / Test

Dự án sử dụng bộ dữ liệu hỏi-đáp bài báo khoa học công khai **QASPER** (`allenai/qasper` v0.3) tải qua [`download_data.py`](download_data.py):

| Tập dữ liệu (Split) | Số bài báo | Vai trò trong dự án |
| :--- | :---: | :--- |
| **Train** (`qasper-train-v0.3.json`) | 888 | Không fine-tune do hệ thống dùng các mô hình pretrained zero-shot (`bge-small-en-v1.5`, `ms-marco-MiniLM-L6-v2`, `Qwen2.5-1.5B-Instruct`). |
| **Validation / Dev** (`qasper-dev-v0.3.json`) | 281 | Trích **50 câu hỏi từ 20 bài báo dev** ([`eval/validate_dev.py`](eval/validate_dev.py)) để kiểm chứng tác dụng của Reranker và khảo sát `chunk_size` (`150`, `250`, `350`) trước khi chạy kiểm thử cuối cùng. |
| **Test** (`qasper-test-v0.3.json`) | 416 | Trích **16 bài báo PDF** tải từ arXiv (`data/pdfs/`) kèm **50 câu hỏi kiểm thử** ([`data/test_50_questions.json`](data/test_50_questions.json)) có `gold_answer` và `evidence` để đánh giá toàn diện Baseline vs Main Model. |

> **Lưu ý:** Thư mục `data/qasper_raw/` được loại khỏi Git (`.gitignore`) để giữ repo gọn nhẹ; các file PDF test, FAISS index (`data/faiss_index.bin`) và bộ 50 câu test (`data/test_50_questions.json`) đã được lưu sẵn trong repo để chạy ngay.

---

## 3. Hướng dẫn Cài đặt & Chạy Dự án

```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv venv
venv\Scripts\activate  # Trên Linux/macOS: source venv/bin/activate

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Tải đầy đủ dữ liệu QASPER (train/dev/test) & 16 PDF test
# (Cần chạy nếu muốn chạy bước validation trên qasper-dev-v0.3.json)
python download_data.py

# 4. Tạo lại FAISS Vector Index từ data/pdfs/ (tùy chọn vì index đã có sẵn)
python src/ingest.py

# 5. Kiểm chứng cấu hình chunking & reranking trên tập Validation (50 câu dev)
python -m eval.validate_dev

# 6. Chạy đánh giá toàn diện trên 50 câu hỏi Test (lưu CSV kết quả)
python -m eval.evaluate

# 7. Tổng hợp bảng số liệu, xuất biểu đồ và in ví dụ phân tích lỗi
python -m eval.analyze_results

# 8. Khởi chạy giao diện Chat UI (mặc định tại http://127.0.0.1:8000)
python app.py
```

Trên Windows, bạn cũng có thể mở nhanh giao diện Chat UI bằng cách chạy file [`run.bat`](run.bat).

### Cấu trúc thư mục

```text
Rag_Document_Chat/
├── app.py                        # Máy chủ Starlette/Uvicorn & API cho Chat UI
├── download_data.py              # Tải QASPER (train/dev/test) & 16 PDF test từ arXiv
├── run.bat                       # Script khởi chạy nhanh Chat UI trên Windows
├── requirements.txt              # Danh sách thư viện Python (PyTorch, HF, FAISS, Starlette...)
├── web/
│   ├── index.html                # Giao diện HTML chính
│   ├── styles.css                # Giao diện, typography và chế độ Sáng/Tối
│   └── app.js                    # Logic hội thoại, tải PDF và hiển thị trích dẫn
├── src/
│   ├── ingest.py                 # Đọc PDF (PyMuPDF), chunking 250/50 và tạo FAISS index
│   ├── retriever.py              # Baseline FAISS retrieval & Cross-Encoder Reranker
│   ├── generator.py              # Sinh câu trả lời với Qwen/Qwen2.5-1.5B-Instruct
│   └── pipeline.py               # Kết nối Retriever + Generator thành RAGPipeline
├── eval/
│   ├── validate_dev.py           # Khảo sát chunk_size & reranker trên 50 câu Validation (dev)
│   ├── evaluate.py               # Đánh giá Baseline vs Main Model trên 50 câu Test
│   ├── analyze_results.py        # Thống kê, vẽ biểu đồ và trích ví dụ thắng/thua
│   ├── dev_validation_summary.csv# Kết quả ablation trên tập Validation
│   ├── results_comparison.csv    # Kết quả chi tiết 50 câu Test
│   └── metrics_comparison.png    # Biểu đồ so sánh Baseline vs Main Model
└── data/
    ├── pdfs/                     # 16 bài báo PDF gốc từ arXiv
    ├── test_50_questions.json    # 50 câu hỏi test kèm gold_answer và evidence
    ├── chunks_metadata.json      # Metadata của 476 chunks
    └── faiss_index.bin           # Chỉ mục vector FAISS IndexFlatIP
```

---

## 4. Kết quả Thực nghiệm

### 4.1. Khảo sát trên tập Validation (`qasper-dev-v0.3.json`, 50 câu hỏi / 20 bài báo)

Kết quả truy xuất trên tập `validation` ([`eval/dev_validation_summary.csv`](eval/dev_validation_summary.csv)) khi khảo sát `chunk_size` (`overlap = 50`, `initial_k = 20`):

| `chunk_size` | Số chunks | Baseline Recall@3 (%) | Main Recall@3 (%) | Baseline Recall@5 (%) | Main Recall@5 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 150 words | 684 | 44.0% | 42.0% | 56.0% | 58.0% |
| **250 words (chọn)** | **347** | **46.0%** | **52.0% (+6.0%)** | **56.0%** | **62.0% (+6.0%)** |
| 350 words | 235 | 52.0% | 56.0% | 62.0% | 62.0% |

Cấu hình `chunk_size = 250 words` (`overlap = 50`) được chọn cho hệ thống chính vì mang lại mức cải thiện rõ rệt nhất từ Reranker (**+6.0 điểm %** ở cả `Recall@3` và `Recall@5`), đồng thời giữ mỗi đoạn văn nằm gọn dưới giới hạn 512 token của các mô hình Cross-Encoder (`ms-marco-MiniLM-L6-v2`) và NLI (`nli-deberta-v3-small`).

### 4.2. Đánh giá chính thức trên 50 câu hỏi Test (`Top-k = 3` cho LLM)

| Chỉ số (Metric) | Baseline (No Reranker) | Main Model (With Reranker) | Chênh lệch |
| :--- | :---: | :---: | :---: |
| **Recall@3 (%)** | 34.00% (17/50) | **42.00% (21/50)** | **+8.00%** |
| **Recall@5 (%)** | 38.00% (19/50) | **48.00% (24/50)** | **+10.00%** |
| **Answer F1 (%)** | 12.52% | **14.32%** | **+1.80%** |
| **Hallucination Rate (%)** | 78.00% (39/50) | **76.00% (38/50)** | **-2.00%** |

![RAG Performance Comparison](eval/metrics_comparison.png)

**Nhận xét nhanh:** Việc bổ sung Cross-Encoder Reranker (`cross-encoder/ms-marco-MiniLM-L6-v2`) giúp cải thiện rõ rệt khả năng tìm đúng đoạn bằng chứng (**+8.0%** Recall@3 và **+10.0%** Recall@5), kéo theo tăng **Answer F1** (+1.80%) và giảm nhẹ tỷ lệ ảo giác (-2.00%). Trên tập 50 câu test: cả hai mô hình cùng truy xuất đúng `13/50` câu, Reranker cứu thành công `8/50` câu mà Baseline sai, Baseline hơn `4/50` câu, và `25/50` câu cả hai đều trượt `Recall@3`.

---

## 5. Phân tích Lỗi (Error Analysis)

### Ví dụ Reranker cứu thành công (Baseline sai → Main Model đúng)

* **Câu hỏi 16 (`1905.00840.pdf`):** *"What was their accuracy score?"*
  * **Gold:** `95.6% on knowledge authoring, 95% on the manually constructed QA dataset and 100% accuracy on the MetaQA dataset`
  * **Baseline (Recall@3=0, F1=0.0714):** Lấy nhầm ngữ cảnh từ bài `1911.10742.pdf` và trả lời `84%` / `77%`.
  * **Main Model (Recall@3=1, F1=0.1905):** Đưa đúng đoạn của bài KALM lên Top-3 và trả lời đúng `KALM achieves an accuracy of 95.6%.`
* **Câu hỏi 42 (`1908.11049.pdf`):** *"What languages does the new dataset contain?"*
  * **Gold:** `English French Arabic`
  * **Baseline (Recall@3=0, F1=0.1429):** Lấy nhầm bài `1805.11937.pdf` (`Czech, Finnish, Turkish, Spanish, Catalan, German, and English`).
  * **Main Model (Recall@3=1, F1=0.5455, Hallucination=0):** Tìm đúng bài và trả lời chính xác `The new dataset contains English, French, and Arabic tweets.`

### Các nguyên nhân lỗi chính & giới hạn thực nghiệm

1. **Truy xuất nhầm bài báo trong chỉ mục gộp chung (Cross-Paper Retrieval Ambiguity — nguyên nhân lớn nhất):**
   Nhiều câu hỏi trong QASPER được đặt theo ngữ cảnh riêng của từng bài mà không nêu tên bài báo (ví dụ: *"What is their evaluation metric?"* ở Q6, *"What baselines did they compare with?"* ở Q11, *"Which tasks are explored in this paper?"* ở Q12). Do toàn bộ 16 PDF được gộp chung vào một FAISS index không lọc metadata theo tài liệu, hệ thống dễ lấy nhầm đoạn từ bài báo khác có cùng từ khóa (ví dụ Q6 của `1611.06322.pdf` bị trả lời `"Perplexity"` từ `1911.10742.pdf`, hay Q12 của `1604.02038.pdf` lại tóm tắt nhiệm vụ FCC từ `1909.09070.pdf`). Thậm chí ở Q32 (`1909.09070.pdf`), dù Reranker đưa được 1 đoạn đúng vào Top-3 (`Recall@3=1`), đoạn đứng đầu từ `2003.13016.pdf` vẫn khiến LLM trả lời nhầm sang dữ liệu pháp lý tiếng Đức.
2. **LLM không kích hoạt từ chối trả lời (`0/50` câu từ chối ở cả hai mô hình):**
   Khi truy xuất nhầm sang bài báo khác (`25/50` câu cả hai đều `Recall@3=0`), các đoạn ngữ cảnh vẫn chứa thuật ngữ khớp bề mặt với câu hỏi chung chung, khiến `Qwen2.5-1.5B-Instruct` tự tin trả lời theo bài báo sai thay vì xuất câu từ chối `"I cannot find the answer in the provided documents."`.
3. **Reranker suy giảm nhẹ ở một số câu hỏi chuyên ngành hẹp (`4/50` câu Baseline hơn Main):**
   Ví dụ ở Q13 (`1911.04474.pdf`) và Q47 (`1907.10676.pdf`), `ms-marco-MiniLM-L6-v2` được huấn luyện trên truy vấn tìm kiếm web MS MARCO nên đôi khi xếp hạng thấp hơn một số đoạn văn học thuật chứa từ khóa khớp trực tiếp với embedding `bge-small-en-v1.5`.
4. **Độ khắt khe của chỉ số `Answer F1` và NLI Hallucination Check:**
   * Nhiều `gold_answer` trong QASPER rất ngắn hoặc dạng nhãn (`"Yes"`, `"No"`, `"Chinese"`, `"14"`, `"English"`), trong khi LLM trả lời cả câu đầy đủ nên token Precision bị giảm mạnh (ví dụ Q33 trả lời đúng `"The captions are in English."` so với `"English"` chỉ đạt `F1 = 0.40`).
   * Bộ kiểm tra NLI (`cross-encoder/nli-deberta-v3-small`) quy cả hai nhãn `neutral` và `contradiction` thành `hallucination = 1` trên từng chunk thô 250 từ trích từ PDF. Do đó ngay cả một số câu trả lời đúng và khớp gần nguyên văn (như Q4 có `base_f1 = 0.913` hay Q48 liệt kê đúng các đặc trưng EEG trong PDF) vẫn bị NLI gán nhãn `neutral` và tính vào tỷ lệ hallucination (`76%–78%`).

### Hướng cải thiện tiếp theo
* Thêm bộ lọc metadata theo tên file PDF (hoặc Hybrid Search BM25 + Dense Retrieval) khi hỏi đáp trên một tài liệu cụ thể để loại bỏ lỗi nhầm sang bài báo khác.
* Dùng Reranker/Embedding tinh chỉnh trên miền văn bản khoa học hoặc thêm bước Query Rewriting bổ sung tên/chủ đề tài liệu.
* Nâng cấp bộ đánh giá faithfulness bằng mô hình LLM-as-a-Judge hoặc tách câu trả lời thành từng mệnh đề (claim-level verification) thay vì chấm NLI thô trên cả đoạn 250 từ.
