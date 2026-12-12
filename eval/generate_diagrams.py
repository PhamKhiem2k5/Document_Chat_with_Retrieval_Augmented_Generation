"""Generate publication-quality English diagrams for slides and the project report.

Outputs:
  1. eval/diagram_data_training_eval.png — QASPER split, validation ablation,
     offline FAISS indexing, and test evaluation pipeline with code functions.
  2. eval/diagram_rag_architecture.png — Online RAG architecture (Baseline vs
     Cross-Encoder Reranker -> Open LLM -> HTML Chat UI) with code functions.
  3. eval/validation_ablation.png — Validation Recall@3 & Recall@5 comparison
     across chunk_size = 150, 250, 350 from eval/dev_validation_summary.csv.
"""

from __future__ import annotations

import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

OUT_DIR = "eval"
DEV_CSV = os.path.join(OUT_DIR, "dev_validation_summary.csv")


def _draw_box(
    ax,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    *,
    facecolor: str = "#FFFFFF",
    edgecolor: str = "#CBD5E1",
    title_color: str = "#0F172A",
    sub_color: str = "#475569",
    title_size: float = 10.5,
    sub_size: float = 8.4,
    lw: float = 1.6,
) -> None:
  """Draw a rounded card box with centered title and optional multi-line subtitle."""
  box = FancyBboxPatch(
      (x, y),
      w,
      h,
      boxstyle="round,pad=0.012,rounding_size=0.022",
      facecolor=facecolor,
      edgecolor=edgecolor,
      linewidth=lw,
      zorder=2,
  )
  ax.add_patch(box)

  cx = x + w / 2.0
  if subtitle:
    ax.text(
        cx,
        y + h * 0.67,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )
    ax.text(
        cx,
        y + h * 0.30,
        subtitle,
        ha="center",
        va="center",
        fontsize=sub_size,
        color=sub_color,
        linespacing=1.35,
        zorder=3,
    )
  else:
    ax.text(
        cx,
        y + h / 2.0,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color=title_color,
        zorder=3,
    )


def _draw_arrow(
    ax,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = "#475569",
    lw: float = 1.6,
    label: str = "",
    label_offset: tuple[float, float] = (0.0, 0.025),
    rad: float = 0.0,
) -> None:
  """Draw a clean directional arrow with an optional label."""
  arrow = FancyArrowPatch(
      start,
      end,
      arrowstyle="-|>,head_length=6,head_width=3.8",
      connectionstyle=f"arc3,rad={rad}",
      color=color,
      linewidth=lw,
      zorder=4,
  )
  ax.add_patch(arrow)
  if label:
    mx = (start[0] + end[0]) / 2.0 + label_offset[0]
    my = (start[1] + end[1]) / 2.0 + label_offset[1]
    ax.text(
        mx,
        my,
        label,
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=color,
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "#FFFFFF",
            "edgecolor": "none",
            "alpha": 0.9,
        },
        zorder=5,
    )


def generate_data_training_eval_diagram() -> str:
  """Generate the Data Split, Indexing, Validation & Evaluation pipeline diagram."""
  fig, ax = plt.subplots(figsize=(14, 7.6))
  ax.set_xlim(0, 1)
  ax.set_ylim(0, 1)
  ax.axis("off")
  fig.patch.set_facecolor("#F8FAFC")
  ax.set_facecolor("#F8FAFC")

  # Header
  ax.text(
      0.5,
      0.955,
      "Offline Data Split, FAISS Indexing, Validation & Evaluation Pipeline",
      ha="center",
      va="center",
      fontsize=15.5,
      fontweight="bold",
      color="#0F172A",
  )
  ax.text(
      0.5,
      0.918,
      "Zero-Shot Pretrained Setup (No Fine-Tuning on Train Split) | QASPER v0.3",
      ha="center",
      va="center",
      fontsize=10.2,
      color="#475569",
  )

  # Stage 1: QASPER Dataset (Left Column)
  _draw_box(
      ax,
      0.03,
      0.71,
      0.22,
      0.145,
      "QASPER v0.3 Dataset",
      "download_data.py:\ndownload_and_extract()",
      facecolor="#EFF6FF",
      edgecolor="#2563EB",
      title_color="#1E3A8A",
  )

  # Three splits
  _draw_box(
      ax,
      0.03,
      0.50,
      0.22,
      0.135,
      "Train Split (888 papers)",
      "qasper-train-v0.3.json\nNot fine-tuned (Zero-Shot)",
      facecolor="#F1F5F9",
      edgecolor="#94A3B8",
      title_color="#334155",
  )
  _draw_box(
      ax,
      0.03,
      0.29,
      0.22,
      0.145,
      "Validation / Dev (281 papers)",
      "qasper-dev-v0.3.json\n50 questions / 20 papers",
      facecolor="#FEF3C7",
      edgecolor="#D97706",
      title_color="#92400E",
  )
  _draw_box(
      ax,
      0.03,
      0.07,
      0.22,
      0.155,
      "Test Split (416 papers)",
      "extract_valid_qas() + arXiv\n16 PDFs | 50 test questions",
      facecolor="#ECFDF5",
      edgecolor="#059669",
      title_color="#065F46",
  )

  _draw_arrow(ax, (0.14, 0.70), (0.14, 0.645), color="#64748B")
  _draw_arrow(ax, (0.02, 0.76), (0.02, 0.37), color="#D97706", rad=0.22)
  _draw_arrow(ax, (0.26, 0.76), (0.26, 0.15), color="#059669", rad=-0.22)

  # Middle Top: Zero-shot Pretrained Models
  _draw_box(
      ax,
      0.32,
      0.66,
      0.31,
      0.195,
      "Pretrained Models (Zero-Shot)",
      "Embedder: BAAI/bge-small-en-v1.5 (384-d)\n"
      "Reranker: cross-encoder/ms-marco-MiniLM-L6-v2\n"
      "Generator: Qwen/Qwen2.5-1.5B-Instruct\n"
      "NLI Checker: cross-encoder/nli-deberta-v3-small",
      facecolor="#FFFFFF",
      edgecolor="#64748B",
      title_size=10.5,
      sub_size=8.3,
  )
  _draw_arrow(
      ax,
      (0.25, 0.568),
      (0.32, 0.73),
      color="#64748B",
      label="No training",
      label_offset=(-0.01, 0.035),
  )

  # Middle Center: Validation Ablation
  _draw_box(
      ax,
      0.32,
      0.36,
      0.31,
      0.22,
      "Validation Ablation (eval/validate_dev.py)",
      "load_dev_subset() -> evaluate_chunk_config()\n"
      "Test chunk_size in {150, 250, 350}, overlap = 50\n"
      "Selected: chunk_size = 250 (+6.0% Recall@3 & @5)\n"
      "Output: eval/dev_validation_summary.csv",
      facecolor="#FFFBEB",
      edgecolor="#D97706",
      title_color="#92400E",
      title_size=10.2,
      sub_size=8.3,
  )
  _draw_arrow(ax, (0.25, 0.365), (0.32, 0.45), color="#D97706")
  _draw_arrow(ax, (0.475, 0.66), (0.475, 0.58), color="#64748B")

  # Middle Bottom: Offline PDF Ingestion & Indexing
  _draw_box(
      ax,
      0.32,
      0.07,
      0.31,
      0.22,
      "Offline PDF Ingestion (src/ingest.py)",
      "build_index() -> extract_pdf_chunks()\n"
      "chunk_text(chunk_size=250, overlap=50) -> 476 chunks\n"
      "SentenceTransformer.encode(normalize=True)\n"
      "faiss.IndexFlatIP -> faiss_index.bin + metadata.json",
      facecolor="#ECFDF5",
      edgecolor="#059669",
      title_color="#065F46",
      title_size=10.2,
      sub_size=8.3,
  )
  _draw_arrow(ax, (0.25, 0.15), (0.32, 0.17), color="#059669")
  _draw_arrow(
      ax,
      (0.475, 0.36),
      (0.475, 0.29),
      color="#D97706",
      label="Best config (250/50)",
      label_offset=(0.085, 0.0),
  )

  # Right Column: Test Evaluation & Analysis
  _draw_box(
      ax,
      0.70,
      0.47,
      0.27,
      0.34,
      "Test Evaluation (eval/evaluate.py)",
      "run_evaluation() on 50 test questions\n"
      "Baseline: retrieve(use_reranker=False)\n"
      "Main: retrieve(use_reranker=True)\n\n"
      "Metrics computed per question:\n"
      "• check_recall_at_k() (Recall@3 & @5)\n"
      "• compute_f1() (SQuAD Answer F1)\n"
      "• HallucinationChecker.is_hallucinated()",
      facecolor="#EFF6FF",
      edgecolor="#2563EB",
      title_color="#1E3A8A",
      title_size=10.5,
      sub_size=8.3,
  )

  _draw_box(
      ax,
      0.70,
      0.07,
      0.27,
      0.29,
      "Results & Analysis (analyze_results.py)",
      "summarize_results() -> results_comparison.csv\n"
      "Exports eval/metrics_comparison.png\n\n"
      "Test Gains (Main vs Baseline):\n"
      "• Recall@3: 34.0% -> 42.0% (+8.0%)\n"
      "• Recall@5: 38.0% -> 48.0% (+10.0%)\n"
      "• Answer F1: 12.52% -> 14.32% (+1.80%)\n"
      "• Hallucination: 78.0% -> 76.0% (-2.0%)",
      facecolor="#F5F3FF",
      edgecolor="#7C3AED",
      title_color="#5B21B6",
      title_size=10.2,
      sub_size=8.2,
  )

  _draw_arrow(ax, (0.63, 0.19), (0.70, 0.56), color="#059669")
  _draw_arrow(ax, (0.63, 0.74), (0.70, 0.70), color="#64748B")
  _draw_arrow(ax, (0.835, 0.47), (0.835, 0.36), color="#2563EB")

  out_path = os.path.join(OUT_DIR, "diagram_data_training_eval.png")
  plt.tight_layout(pad=0.6)
  plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor())
  plt.close(fig)
  return out_path


def generate_rag_architecture_diagram() -> str:
  """Generate the Online RAG Architecture & Code Function Flow diagram."""
  fig, ax = plt.subplots(figsize=(14, 7.6))
  ax.set_xlim(0, 1)
  ax.set_ylim(0, 1)
  ax.axis("off")
  fig.patch.set_facecolor("#F8FAFC")
  ax.set_facecolor("#F8FAFC")

  # Header
  ax.text(
      0.5,
      0.955,
      "System Architecture & Online RAG Inference Flow",
      ha="center",
      va="center",
      fontsize=15.5,
      fontweight="bold",
      color="#0F172A",
  )
  ax.text(
      0.5,
      0.918,
      "HTML/CSS/JS Frontend + Starlette API + Two-Stage Retrieval & Grounded Open LLM",
      ha="center",
      va="center",
      fontsize=10.2,
      color="#475569",
  )

  # Left: Web UI + Starlette Server
  _draw_box(
      ax,
      0.045,
      0.57,
      0.215,
      0.27,
      "HTML Chat UI (web/)",
      "index.html + styles.css + app.js\n\n"
      "• submitQuestion() -> POST /api/ask\n"
      "• uploadSelectedFiles() -> /api/upload\n"
      "• renderSafeMarkdown()\n"
      "• buildSourceCard() (PDF, page, score)",
      facecolor="#FFFFFF",
      edgecolor="#2563EB",
      title_color="#1E3A8A",
      sub_size=8.1,
  )

  _draw_box(
      ax,
      0.045,
      0.17,
      0.215,
      0.28,
      "Starlette Backend (app.py)",
      "PipelineManager (async warmup + op_lock)\n\n"
      "• api_status() -> GET /api/status\n"
      "• api_ask() -> _ask_sync()\n"
      "• api_upload() -> _index_pdfs_sync()\n"
      "• serve_pdf() -> GET /pdfs/{file}",
      facecolor="#F1F5F9",
      edgecolor="#475569",
      title_color="#0F172A",
      sub_size=8.1,
  )

  _draw_arrow(
      ax,
      (0.152, 0.56),
      (0.152, 0.46),
      color="#2563EB",
      label="HTTP / JSON",
      label_offset=(0.055, 0.0),
  )

  # Center-Left: Pipeline & FAISS
  _draw_box(
      ax,
      0.32,
      0.59,
      0.225,
      0.21,
      "RAGPipeline (src/pipeline.py)",
      "ask(question, top_k, use_reranker, lang)\n\n"
      "Stage 1: RAGRetriever.retrieve()\n"
      "BAAI/bge-small-en-v1.5 + search_faiss_candidates()",
      facecolor="#EFF6FF",
      edgecolor="#2563EB",
      title_color="#1E3A8A",
      sub_size=8.0,
  )

  _draw_box(
      ax,
      0.32,
      0.17,
      0.225,
      0.24,
      "FAISS Vector Store",
      "data/faiss_index.bin (IndexFlatIP)\n"
      "data/chunks_metadata.json (476 chunks)\n\n"
      "Runtime PDF Ingestion:\n"
      "extract_pdf_chunks() -> add_chunks()",
      facecolor="#ECFDF5",
      edgecolor="#059669",
      title_color="#065F46",
      sub_size=8.0,
  )

  _draw_arrow(
      ax,
      (0.268, 0.36),
      (0.312, 0.66),
      color="#2563EB",
      label="_ask_sync()",
      label_offset=(0.005, -0.04),
  )
  _draw_arrow(
      ax,
      (0.268, 0.27),
      (0.312, 0.27),
      color="#059669",
      label="upload",
      label_offset=(0.0, 0.03),
  )
  _draw_arrow(ax, (0.432, 0.42), (0.432, 0.58), color="#059669")

  # Middle-Right: Baseline vs Main Reranker
  _draw_box(
      ax,
      0.595,
      0.66,
      0.175,
      0.17,
      "Baseline Mode",
      "use_reranker = False\nDirect Top-k Cosine\nSimilarity from FAISS",
      facecolor="#F1F5F9",
      edgecolor="#64748B",
      title_color="#334155",
      sub_size=8.2,
  )

  _draw_box(
      ax,
      0.595,
      0.38,
      0.175,
      0.21,
      "Main Model (Rerank)",
      "use_reranker = True\nFetch initial_k = 20\nrerank_candidates() via\nms-marco-MiniLM-L6-v2",
      facecolor="#DBEAFE",
      edgecolor="#2563EB",
      title_color="#1E3A8A",
      sub_size=8.0,
  )

  _draw_arrow(ax, (0.555, 0.73), (0.588, 0.74), color="#64748B")
  _draw_arrow(ax, (0.555, 0.65), (0.588, 0.50), color="#2563EB")

  # Right: Generator & Output
  _draw_box(
      ax,
      0.81,
      0.47,
      0.165,
      0.34,
      "Open LLM Generator",
      "src/generator.py:\nRAGGenerator.generate()\n\n"
      "Qwen2.5-1.5B-Instruct\n"
      "do_sample = False\n"
      "max_new_tokens = 180\n"
      "torch.inference_mode()\n"
      "Strict Context + Refusal",
      facecolor="#F5F3FF",
      edgecolor="#7C3AED",
      title_color="#5B21B6",
      title_size=10.0,
      sub_size=8.0,
  )

  _draw_box(
      ax,
      0.62,
      0.13,
      0.355,
      0.19,
      "Grounded Response + Verifiable Citations",
      "• Concise bilingual answer (VI / EN) + latency & mode caption\n"
      "• Expandable Cited Sources: [idx] PDF file, Page #, Rerank / Cosine score\n"
      "• Direct PDF preview via /pdfs/{filename}",
      facecolor="#ECFDF5",
      edgecolor="#059669",
      title_color="#065F46",
      title_size=10.0,
      sub_size=8.1,
  )

  _draw_arrow(ax, (0.778, 0.74), (0.805, 0.70), color="#64748B")
  _draw_arrow(ax, (0.778, 0.48), (0.805, 0.57), color="#2563EB")
  _draw_arrow(ax, (0.89, 0.46), (0.89, 0.33), color="#7C3AED")

  # Clean orthogonal return path along the bottom and far left (never crosses boxes)
  ax.plot(
      [0.79, 0.79, 0.018, 0.018],
      [0.12, 0.055, 0.055, 0.705],
      color="#059669",
      linewidth=1.7,
      zorder=4,
  )
  _draw_arrow(ax, (0.018, 0.705), (0.038, 0.705), color="#059669", lw=1.7)
  ax.text(
      0.40,
      0.055,
      "JSON response rendered in Chat UI (answer + cited sources)",
      ha="center",
      va="center",
      fontsize=8.4,
      fontweight="bold",
      color="#065F46",
      bbox={
          "boxstyle": "round,pad=0.25",
          "facecolor": "#F8FAFC",
          "edgecolor": "none",
      },
      zorder=5,
  )

  out_path = os.path.join(OUT_DIR, "diagram_rag_architecture.png")
  plt.tight_layout(pad=0.6)
  plt.savefig(out_path, dpi=300, facecolor=fig.get_facecolor())
  plt.close(fig)
  return out_path


def generate_validation_ablation_chart() -> str:
  """Plot Validation Recall@3 and Recall@5 across chunk sizes."""
  if not os.path.exists(DEV_CSV):
    raise FileNotFoundError(f"Missing {DEV_CSV}. Run 'python -m eval.validate_dev' first.")

  df = pd.read_csv(DEV_CSV)
  labels = [f"{int(c)} words\n({int(n)} chunks)" for c, n in zip(df["chunk_size"], df["num_chunks"])]
  x = np.arange(len(labels))
  width = 0.19

  fig, ax = plt.subplots(figsize=(9.2, 5.0))
  fig.patch.set_facecolor("#FFFFFF")
  ax.set_facecolor("#FFFFFF")

  b_r3 = ax.bar(x - 1.5 * width, df["base_recall@3 (%)"], width, label="Baseline Recall@3", color="#94A3B8")
  m_r3 = ax.bar(x - 0.5 * width, df["main_recall@3 (%)"], width, label="Main Recall@3 (+Reranker)", color="#2563EB")
  b_r5 = ax.bar(x + 0.5 * width, df["base_recall@5 (%)"], width, label="Baseline Recall@5", color="#64748B")
  m_r5 = ax.bar(x + 1.5 * width, df["main_recall@5 (%)"], width, label="Main Recall@5 (+Reranker)", color="#059669")

  ax.set_ylabel("Recall (%)", fontsize=10.5)
  ax.set_title(
      "Validation Ablation Across Chunk Sizes (50 Dev Questions, overlap=50)",
      fontsize=12.5,
      fontweight="bold",
      pad=12,
  )
  ax.set_xticks(x)
  ax.set_xticklabels(labels, fontsize=9.8)
  ax.set_ylim(0, 76)
  ax.grid(axis="y", linestyle="--", alpha=0.45)
  ax.legend(ncol=2, frameon=True, fontsize=9.0, loc="upper left")

  for bar in list(b_r3) + list(m_r3) + list(b_r5) + list(m_r5):
    h = bar.get_height()
    ax.annotate(
        f"{h:.0f}%",
        xy=(bar.get_x() + bar.get_width() / 2, h),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        va="bottom",
        fontsize=8.3,
    )

  out_path = os.path.join(OUT_DIR, "validation_ablation.png")
  plt.tight_layout()
  plt.savefig(out_path, dpi=300)
  plt.close(fig)
  return out_path


def main() -> None:
  os.makedirs(OUT_DIR, exist_ok=True)
  p1 = generate_data_training_eval_diagram()
  p2 = generate_rag_architecture_diagram()
  p3 = generate_validation_ablation_chart()
  print("Generated diagrams:")
  for p in (p1, p2, p3):
    print(f"  - {p}")


if __name__ == "__main__":
  main()
