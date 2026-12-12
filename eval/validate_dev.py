"""Validation split (qasper-dev-v0.3.json) retrieval ablation script.

Evaluates Baseline (FAISS cosine retrieval only) vs Main Model (+ Cross-Encoder
reranker) across chunk sizes on 50 answerable questions from the official
QASPER validation/dev split without touching the test index on disk.
"""

import json
import os
import faiss
import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder, SentenceTransformer
from eval.evaluate import check_recall_at_k
from src.ingest import EMBEDDING_MODEL, chunk_text
from src.retriever import (
    RERANKER_MODEL,
    rerank_candidates,
    search_faiss_candidates,
)

DEV_FILE = "data/qasper_raw/qasper-dev-v0.3.json"
OUT_CSV = "eval/dev_validation_summary.csv"
MAX_QUESTIONS = 50


def load_dev_subset(dev_path: str, max_questions: int = MAX_QUESTIONS):
  if not os.path.exists(dev_path):
    raise FileNotFoundError(
        f"Không tìm thấy {dev_path}. Hãy chạy 'python download_data.py' trước."
    )

  with open(dev_path, "r", encoding="utf-8") as f:
    dev_data = json.load(f)

  papers = {}
  questions = []

  for paper_id, paper in dev_data.items():
    if len(questions) >= max_questions:
      break

    valid_qas = []
    for qa in paper.get("qas", []):
      answers = qa.get("answers", [])
      if not answers:
        continue
      first_ans = answers[0].get("answer", {})
      if first_ans.get("unanswerable", True):
        continue
      evidence = [
          ev.strip() for ev in first_ans.get("evidence", []) if ev.strip()
      ]
      if not evidence:
        continue
      valid_qas.append({
          "paper_id": paper_id,
          "pdf_file": paper_id,
          "question": qa["question"],
          "evidence": evidence,
      })

    if not valid_qas:
      continue

    full_sections = []
    for sec in paper.get("full_text", []):
      sec_name = sec.get("section_name") or ""
      paragraphs = [p.strip() for p in sec.get("paragraphs", []) if p.strip()]
      if sec_name:
        full_sections.append(sec_name)
      full_sections.extend(paragraphs)

    paper_text = " ".join(" ".join(full_sections).split())
    if not paper_text:
      continue

    papers[paper_id] = paper_text
    for item in valid_qas:
      if len(questions) >= max_questions:
        break
      questions.append(item)

  return papers, questions


def evaluate_chunk_config(
    papers: dict,
    questions: list,
    embedder: SentenceTransformer,
    reranker: CrossEncoder,
    chunk_size: int,
    overlap: int = 50,
    initial_k: int = 20,
):
  chunks = []
  for paper_id, text in papers.items():
    for c_text in chunk_text(text, chunk_size=chunk_size, overlap=overlap):
      chunks.append({"source": paper_id, "text": c_text})

  embeddings = embedder.encode(
      [c["text"] for c in chunks],
      batch_size=32,
      show_progress_bar=False,
      normalize_embeddings=True,
  )
  embeddings = np.array(embeddings, dtype="float32")
  index = faiss.IndexFlatIP(embeddings.shape[1])
  index.add(embeddings)

  q_vecs = embedder.encode(
      [q["question"] for q in questions],
      batch_size=32,
      show_progress_bar=False,
      normalize_embeddings=True,
  )
  q_vecs = np.array(q_vecs, dtype="float32")

  base_r3, base_r5 = [], []
  main_r3, main_r5 = [], []

  for q_idx, item in enumerate(questions):
    q = item["question"]
    target = item["pdf_file"]
    ev = item["evidence"]
    q_vec = q_vecs[q_idx : q_idx + 1]

    candidates = search_faiss_candidates(index, chunks, q_vec, initial_k)

    base_r3.append(check_recall_at_k(candidates[:3], target, ev))
    base_r5.append(check_recall_at_k(candidates[:5], target, ev))

    reranked = rerank_candidates(q, candidates, reranker, top_k=5)

    main_r3.append(check_recall_at_k(reranked[:3], target, ev))
    main_r5.append(check_recall_at_k(reranked[:5], target, ev))

  return {
      "chunk_size": chunk_size,
      "overlap": overlap,
      "num_chunks": len(chunks),
      "base_recall@3 (%)": round(float(np.mean(base_r3)) * 100, 2),
      "main_recall@3 (%)": round(float(np.mean(main_r3)) * 100, 2),
      "base_recall@5 (%)": round(float(np.mean(base_r5)) * 100, 2),
      "main_recall@5 (%)": round(float(np.mean(main_r5)) * 100, 2),
  }


def main():
  papers, questions = load_dev_subset(DEV_FILE, MAX_QUESTIONS)
  print(
      f"Đã nạp {len(questions)} câu hỏi từ {len(papers)} bài báo thuộc tập"
      " validation (dev)."
  )

  embedder = SentenceTransformer(EMBEDDING_MODEL)
  reranker = CrossEncoder(RERANKER_MODEL)

  rows = []
  for size in [150, 250, 350]:
    print(f"Đang đánh giá validation với chunk_size={size}...")
    rows.append(
        evaluate_chunk_config(papers, questions, embedder, reranker, size)
    )

  summary_df = pd.DataFrame(rows)
  summary_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
  print("\n=== KẾT QUẢ ABLATION TRÊN TẬP VALIDATION (50 CÂU DEV) ===")
  print(summary_df.to_string(index=False))
  print(f"\nĐã lưu bảng tổng hợp validation tại: {OUT_CSV}")


if __name__ == "__main__":
  main()
