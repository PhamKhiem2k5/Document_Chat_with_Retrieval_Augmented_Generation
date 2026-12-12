# Document Chat with Retrieval-Augmented Generation (RAG)

An academic PDF Question-Answering system built with **Retrieval-Augmented Generation (RAG)**, comparing **Dense Embedding Retrieval** (Baseline) against **Cross-Encoder Reranking** (Main Model) paired with a local **Open LLM** and an interactive HTML chat interface with verifiable source citations.

* **Project:** Project 3 — Document Chat with Retrieval-Augmented Generation (Team 27)
* **Student:** Phạm Ngô Văn Khiêm (Student ID: `29211355729`, Solo Team)

---

## 1. System Architecture & Models

* **PDF Parser & Chunking ([`src/ingest.py`](src/ingest.py)):** `PyMuPDF` (`pymupdf`) extracts text page-by-page via `extract_pdf_chunks()`, cleans hyphenated line breaks (`-\n`), and splits passages via `chunk_text()` using `chunk_size = 250` words and `overlap = 50` words (**476 chunks** total across **16 arXiv PDF papers**).
* **Dense Retrieval — Baseline ([`src/retriever.py`](src/retriever.py)):** `BAAI/bge-small-en-v1.5` (384-d L2-normalized embeddings) indexed in **FAISS** (`IndexFlatIP`, equivalent to Cosine Similarity). When `use_reranker=False`, `search_faiss_candidates()` returns the Top-$k$ passages directly.
* **Cross-Encoder Reranker — Main Model ([`src/retriever.py`](src/retriever.py)):** `cross-encoder/ms-marco-MiniLM-L6-v2` fetches Top-20 candidates (`initial_k=20`) from FAISS and rescores every `(query, passage)` pair via `rerank_candidates()` to select the Top-$k$ most relevant passages (`use_reranker=True`).
* **Open LLM Generator ([`src/generator.py`](src/generator.py)):** `Qwen/Qwen2.5-1.5B-Instruct` generates concise grounded answers (`do_sample=False`, `max_new_tokens=180`, `torch.inference_mode()`) using only the retrieved Top-$k$ context passages, returning source metadata (`source`, `page`, `snippet`) and an explicit refusal prompt when context is insufficient.
* **Hallucination Evaluator ([`eval/evaluate.py`](eval/evaluate.py)):** `cross-encoder/nli-deberta-v3-small` checks chunk-level entailment (`HallucinationChecker.is_hallucinated()`) against each of the Top-3 context passages read by the LLM.
* **Web Chat UI & Backend ([`app.py`](app.py) & [`web/`](web/)):** Pure HTML/CSS/JS frontend ([`web/index.html`](web/index.html), [`web/styles.css`](web/styles.css), [`web/app.js`](web/app.js)) served by **Starlette + Uvicorn**:
  * Non-blocking background model warmup (`PipelineManager` + ASGI `lifespan`) with thread-safe `op_lock`.
  * REST routes: `GET /`, `GET /api/status`, `POST /api/ask`, `POST /api/upload`, `GET /pdfs/{filename}`.
  * Features: bilingual UI (`Tiếng Việt` / `English`), Light/Dark theme toggle, live Reranker switch, `Top-k` (`1–5`) slider, 4 clickable sample questions, runtime PDF upload & indexing (`RAGRetriever.add_chunks()`), direct PDF preview, and collapsible **Cited Sources** cards (`source`, `page`, `Rerank`/`Cosine` score, passage text).

---

## 2. Code & Function Flow Diagrams (For 5-Slide Presentation & Report)

### 2.1. Offline Data Preparation & FAISS Indexing (`download_data.py` → `src/ingest.py`)

```mermaid
flowchart LR
    A["download_data.py: download_and_extract()"] --> B["AllenAI QASPER v0.3 JSONs"]
    B --> C["extract_valid_qas() + arXiv PDF Download"]
    C --> D["data/pdfs/ (16 PDFs) + data/test_50_questions.json"]
    D --> E["src/ingest.py: build_index()"]
    E --> F["extract_pdf_chunks(chunk_size=250, overlap=50)"]
    F --> G["chunk_text() -> 476 Chunks"]
    G --> H["BAAI/bge-small-en-v1.5 encode(normalize=True)"]
    H --> I["faiss.IndexFlatIP -> data/faiss_index.bin + chunks_metadata.json"]
```

### 2.2. Online RAG Pipeline & Web UI Request Flow (`web/` → `app.py` → `src/`)

```mermaid
flowchart TD
    UI["web/app.js: submitQuestion() / uploadSelectedFiles()"] -->|"POST /api/ask"| API_ASK["app.py: api_ask() -> _ask_sync()"]
    UI -->|"POST /api/upload"| API_UP["app.py: api_upload() -> _index_pdfs_sync()"]
    UI -->|"GET /api/status"| API_ST["app.py: api_status()"]

    API_UP --> EXT["src/ingest.py: extract_pdf_chunks()"]
    EXT --> ADD["RAGRetriever.add_chunks() -> FAISS Index"]

    API_ASK --> PIPE["src/pipeline.py: RAGPipeline.ask()"]
    PIPE --> RET["src/retriever.py: RAGRetriever.retrieve()"]
    RET --> FAISS["search_faiss_candidates()"]

    FAISS -->|"use_reranker=False (Baseline)"| TOPK["Select Top-k Dense Passages"]
    FAISS -->|"use_reranker=True (Main, initial_k=20)"| RERANK["rerank_candidates() via ms-marco-MiniLM-L6-v2"]
    RERANK --> TOPK

    TOPK --> GEN["src/generator.py: RAGGenerator.generate()"]
    GEN --> LLM["Qwen2.5-1.5B-Instruct (torch.inference_mode)"]
    LLM --> RESP["JSON: answer, elapsed, chunks (source, page, score)"]
    RESP --> RENDER["web/app.js: renderSafeMarkdown() + buildSourceCard()"]
```

### 2.3. Validation & Test Evaluation Pipeline (`eval/`)

```mermaid
flowchart LR
    DEV["qasper-dev-v0.3.json"] --> VAL["eval/validate_dev.py: load_dev_subset()"]
    VAL --> ABL["evaluate_chunk_config(150, 250, 350)"]
    ABL --> CSV_DEV["eval/dev_validation_summary.csv"]

    TEST["data/test_50_questions.json"] --> EVAL["eval/evaluate.py: run_evaluation()"]
    EVAL --> BASE["Baseline: retrieve(use_reranker=False)"]
    EVAL --> MAIN["Main Model: retrieve(use_reranker=True)"]
    BASE --> METRICS["check_recall_at_k() | compute_f1() | HallucinationChecker.is_hallucinated()"]
    MAIN --> METRICS
    METRICS --> CSV_TEST["eval/results_comparison.csv"]
    CSV_TEST --> ANA["eval/analyze_results.py: summarize_results() -> main()"]
    ANA --> PNG["eval/metrics_comparison.png"]
```

---

## 3. Dataset & Train / Validation / Test Split

The project uses the public scientific paper QA dataset **QASPER** (`allenai/qasper` v0.3), downloaded via [`download_data.py`](download_data.py):

| Split | Papers | Role in Project |
| :--- | :---: | :--- |
| **Train** (`qasper-train-v0.3.json`) | 888 | Not fine-tuned; all retrieval, reranking, and generation models run zero-shot pretrained. |
| **Validation / Dev** (`qasper-dev-v0.3.json`) | 281 | Sampled **50 questions across 20 dev papers** ([`eval/validate_dev.py`](eval/validate_dev.py)) for `chunk_size` ablation (`150`, `250`, `350`) and reranker validation prior to final testing. |
| **Test** (`qasper-test-v0.3.json`) | 416 | Sampled **16 arXiv PDFs** (`data/pdfs/`) with **50 test questions** ([`data/test_50_questions.json`](data/test_50_questions.json)) containing `gold_answer` and `evidence` for Baseline vs. Main Model evaluation. |

> **Note:** `data/qasper_raw/` is ignored in `.gitignore` to keep the repository lightweight; the 16 test PDFs, prebuilt FAISS index (`data/faiss_index.bin`), chunk metadata (`data/chunks_metadata.json`), and 50 test questions (`data/test_50_questions.json`) are included so the system runs out of the box.

---

## 4. Setup & How to Run

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate  # Linux/macOS: source venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download QASPER (train/dev/test) & 16 arXiv test PDFs
# (Required if running validation on qasper-dev-v0.3.json)
python download_data.py

# 4. Rebuild the FAISS Vector Index from data/pdfs/ (optional; prebuilt index included)
python -m src.ingest

# 5. Run chunking & reranking ablation on the Validation split (50 dev questions)
python -m eval.validate_dev

# 6. Run full evaluation on the 50 Test questions (saves CSV results)
python -m eval.evaluate

# 7. Summarize metrics, export chart, and print error analysis examples
python -m eval.analyze_results

# 7b. Export English architecture & pipeline diagrams for slides/report (optional; already generated)
python -m eval.generate_diagrams

# 8. Launch the HTML Chat UI (opens http://127.0.0.1:8000; supports --host, --port, --no-browser)
python app.py
```

On Windows, you can also double-click [`run.bat`](run.bat) to start the web server automatically using `venv\Scripts\python.exe`.

### Repository Structure

```text
Rag_Document_Chat/
├── app.py                         # Starlette/Uvicorn server, REST API & static UI hosting
├── download_data.py               # Downloads QASPER v0.3 splits & 16 arXiv test PDFs
├── run.bat                        # Windows one-click launcher for the Chat UI
├── requirements.txt               # Python dependencies (PyTorch, HF, FAISS, PyMuPDF, Starlette...)
├── README.md                      # Project documentation, diagrams, setup & results
├── .gitignore                     # Excludes venv/, __pycache__/, *.pyc, data/qasper_raw/
├── src/
│   ├── __init__.py
│   ├── ingest.py                  # PDF parsing (PyMuPDF), 250/50 chunking & FAISS index builder
│   ├── retriever.py               # Baseline FAISS retrieval, Cross-Encoder Reranker & add_chunks
│   ├── generator.py               # Grounded answer generation with Qwen/Qwen2.5-1.5B-Instruct
│   └── pipeline.py                # Connects RAGRetriever and RAGGenerator into RAGPipeline
├── web/
│   ├── index.html                 # Main HTML chat interface
│   ├── styles.css                 # Layout, typography & Light/Dark theme styles
│   └── app.js                     # Chat logic, PDF upload, bilingual VI/EN & citations UI
├── eval/
│   ├── __init__.py
│   ├── validate_dev.py              # Chunk size & reranker ablation on 50 Validation questions
│   ├── evaluate.py                  # Baseline vs. Main Model evaluation on 50 Test questions
│   ├── analyze_results.py           # Metrics summary, chart export & win/fail case extraction
│   ├── generate_diagrams.py         # Generates English architecture, pipeline & ablation PNGs
│   ├── dev_validation_summary.csv   # Validation ablation summary table
│   ├── results_comparison.csv       # Per-question evaluation results on 50 Test questions
│   ├── metrics_comparison.png       # Bar chart comparing Baseline vs. Main Model
│   ├── validation_ablation.png      # Validation Recall@3 & Recall@5 ablation chart
│   ├── diagram_data_training_eval.png # Data split, indexing, validation & evaluation diagram
│   └── diagram_rag_architecture.png   # Online RAG architecture & Web UI request flow diagram
└── data/
    ├── pdfs/                      # 16 arXiv research paper PDFs
    ├── test_50_questions.json     # 50 test questions with gold_answer and evidence
    ├── chunks_metadata.json       # Metadata for 476 indexed chunks
    ├── faiss_index.bin            # Prebuilt FAISS IndexFlatIP vector index
    └── qasper_raw/                # Raw QASPER archives/JSONs via download_data.py (ignored)
```

---

## 5. Experimental Results

### 5.1. Validation Ablation (`qasper-dev-v0.3.json`, 50 questions / 20 papers)

Retrieval results on the `validation` split ([`eval/dev_validation_summary.csv`](eval/dev_validation_summary.csv)) across `chunk_size` settings (`overlap = 50`, `initial_k = 20`):

| `chunk_size` | Chunks | Baseline Recall@3 (%) | Main Recall@3 (%) | Baseline Recall@5 (%) | Main Recall@5 (%) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 150 words | 684 | 44.0% | 42.0% | 56.0% | 58.0% |
| **250 words (selected)** | **347** | **46.0%** | **52.0% (+6.0%)** | **56.0%** | **62.0% (+6.0%)** |
| 350 words | 235 | 52.0% | 56.0% | 62.0% | 62.0% |

`chunk_size = 250 words` (`overlap = 50`) was selected because it delivered the strongest consistent gain from reranking (**+6.0 percentage points** on both `Recall@3` and `Recall@5`) while keeping every chunk safely within the 512-token limit of `ms-marco-MiniLM-L6-v2` and `nli-deberta-v3-small`.

### 5.2. Test Evaluation (50 Test Questions, `Top-k = 3` for LLM)

| Metric | Baseline (No Reranker) | Main Model (With Reranker) | Delta |
| :--- | :---: | :---: | :---: |
| **Recall@3 (%)** | 34.00% (17/50) | **42.00% (21/50)** | **+8.00%** |
| **Recall@5 (%)** | 38.00% (19/50) | **48.00% (24/50)** | **+10.00%** |
| **Answer F1 (%)** | 12.52% | **14.32%** | **+1.80%** |
| **Hallucination Rate (%)** | 78.00% (39/50) | **76.00% (38/50)** | **-2.00%** |

![RAG Performance Comparison](eval/metrics_comparison.png)

**Summary:** Adding the Cross-Encoder reranker (`cross-encoder/ms-marco-MiniLM-L6-v2`) significantly improves evidence retrieval (**+8.00%** Recall@3 and **+10.00%** Recall@5), raising **Answer F1** (+1.80%) and slightly reducing hallucination rate (-2.00%). Breakdown across the 50 test questions: both models succeeded on `13/50`, the reranker rescued `8/50` Baseline misses, Baseline outperformed on `4/50`, and both missed `Recall@3` on `25/50`.

---

## 6. Error Analysis

### Reranker Rescue Examples (Baseline Miss → Main Model Hit)

* **Question 16 (`1905.00840.pdf`):** *"What was their accuracy score?"*
  * **Gold:** `95.6% on knowledge authoring, 95% on the manually constructed QA dataset and 100% accuracy on the MetaQA dataset`
  * **Baseline (Recall@3=0, F1=0.0714):** Retrieved the wrong paper (`1911.10742.pdf`) and answered `84%` / `77%`.
  * **Main Model (Recall@3=1, F1=0.1905):** Promoted the KALM passage into Top-3 and correctly answered `KALM achieves an accuracy of 95.6%.`
* **Question 42 (`1908.11049.pdf`):** *"What languages does the new dataset contain?"*
  * **Gold:** `English French Arabic`
  * **Baseline (Recall@3=0, F1=0.1429):** Retrieved the wrong paper (`1805.11937.pdf`: `Czech, Finnish, Turkish, Spanish, Catalan, German, and English`).
  * **Main Model (Recall@3=1, F1=0.5455, Hallucination=0):** Retrieved the target paper and answered `The new dataset contains English, French, and Arabic tweets.`

### Primary Failure Modes & Limitations

1. **Cross-Paper Retrieval Ambiguity (Largest Error Source):**
   Many QASPER questions are phrased relative to a single paper without naming it (e.g., *"What is their evaluation metric?"* in Q6, *"What baselines did they compare with?"* in Q11, *"Which tasks are explored in this paper?"* in Q12). Because all 16 PDFs share a single un-filtered FAISS index, dense retrieval often pulls chunks from another paper sharing similar terminology (e.g., Q6 of `1611.06322.pdf` answered `"Perplexity"` from `1911.10742.pdf`; Q12 of `1604.02038.pdf` pulled from `1909.09070.pdf`). Even in Q32 (`1909.09070.pdf`), although the reranker placed one target chunk into Top-3 (`Recall@3=1`), a higher-ranked chunk from `2003.13016.pdf` misled the LLM.
2. **Missing Refusal Trigger (`0/50` Refusals on Both Models):**
   When retrieval selects the wrong paper (`25/50` mutual misses), the returned passages still contain surface-matching keywords, causing `Qwen2.5-1.5B-Instruct` to answer confidently from the wrong paper instead of outputting `"I cannot find the answer in the provided documents."`.
3. **Domain Mismatch in Web-Trained Reranker (`4/50` Baseline > Main):**
   In narrow academic queries such as Q13 (`1911.04474.pdf`) and Q47 (`1907.10676.pdf`), `ms-marco-MiniLM-L6-v2` (trained on MS MARCO web search) occasionally ranked relevant scientific passages lower than `bge-small-en-v1.5`.
4. **Strictness of Token F1 & Chunk-Level NLI Evaluation:**
   * Many QASPER gold answers are ultra-short labels (`"Yes"`, `"No"`, `"Chinese"`, `"14"`, `"English"`), penalizing full-sentence LLM answers in token Precision (e.g., Q33 `"The captions are in English."` vs `"English"` yields `F1 = 0.40`).
   * The NLI checker (`cross-encoder/nli-deberta-v3-small`) counts both `neutral` and `contradiction` against raw 250-word PDF chunks as `hallucination = 1`, flagging even accurate answers (such as Q4 with `base_f1 = 0.913` or Q48 listing exact EEG features).

### Future Improvements

* Add **metadata filtering** per PDF filename and **Hybrid Search (BM25 + Dense Retrieval)** to eliminate cross-paper retrieval collisions.
* Use domain-adapted scientific retrievers/rerankers or **Query Rewriting** with paper titles/topics.
* Upgrade faithfulness evaluation to **claim-level verification** or **LLM-as-a-Judge** rather than raw 250-word NLI scoring.
