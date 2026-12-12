import json
from typing import Any

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.ingest import EMBEDDING_MODEL, INDEX_PATH, METADATA_PATH

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"


def search_faiss_candidates(
    index: faiss.Index,
    chunks: list[dict[str, Any]],
    query_vec: np.ndarray,
    fetch_k: int,
) -> list[dict[str, Any]]:
  """Tìm kiếm top fetch_k đoạn ứng viên từ FAISS index."""
  k = min(fetch_k, len(chunks))
  if k <= 0:
    return []

  scores, indices = index.search(query_vec, k)
  candidates: list[dict[str, Any]] = []
  for score, idx in zip(scores[0], indices[0]):
    if idx == -1:
      continue
    item = dict(chunks[idx])
    item["retrieval_score"] = float(score)
    candidates.append(item)
  return candidates


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    reranker: CrossEncoder,
    top_k: int,
) -> list[dict[str, Any]]:
  """Chấm điểm lại các đoạn ứng viên bằng Cross-Encoder và chọn top_k."""
  if not candidates:
    return []
  pairs = [(query, c["text"]) for c in candidates]
  rerank_scores = reranker.predict(pairs, show_progress_bar=False)
  reranked = []
  for c, r_score in zip(candidates, rerank_scores):
    item = dict(c)
    item["rerank_score"] = float(r_score)
    reranked.append(item)
  reranked.sort(key=lambda x: x["rerank_score"], reverse=True)
  return reranked[:top_k]


class RAGRetriever:

  def __init__(self) -> None:
    self.index = faiss.read_index(INDEX_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
      self.chunks: list[dict[str, Any]] = json.load(f)

    self.embedder = SentenceTransformer(EMBEDDING_MODEL)
    self.reranker = CrossEncoder(RERANKER_MODEL)

  def add_chunks(self, new_chunks: list[dict[str, Any]]) -> int:
    """Mã hóa và thêm các đoạn văn mới vào FAISS index đang chạy."""
    if not new_chunks:
      return 0

    base_id = len(self.chunks)
    prepared: list[dict[str, Any]] = []
    for idx, item in enumerate(new_chunks):
      chunk_copy = dict(item)
      chunk_copy["chunk_id"] = base_id + idx
      prepared.append(chunk_copy)

    embeddings = self.embedder.encode(
        [c["text"] for c in prepared],
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    self.index.add(np.asarray(embeddings, dtype="float32"))
    self.chunks.extend(prepared)
    return len(prepared)

  def retrieve(
      self,
      query: str,
      top_k: int = 3,
      use_reranker: bool = True,
      initial_k: int = 20,
  ) -> list[dict[str, Any]]:
    query_vec = self.embedder.encode(
        [query], normalize_embeddings=True, show_progress_bar=False
    )
    query_vec = np.asarray(query_vec, dtype="float32")

    # Nếu không dùng Reranker (Baseline), chỉ cần tìm trực tiếp top_k từ FAISS
    fetch_k = initial_k if use_reranker else top_k
    candidates = search_faiss_candidates(
        self.index, self.chunks, query_vec, fetch_k
    )

    if not use_reranker or not candidates:
      return candidates[:top_k]

    return rerank_candidates(query, candidates, self.reranker, top_k)
