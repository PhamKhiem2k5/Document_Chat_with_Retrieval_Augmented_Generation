import glob
import json
import os
from typing import Any

import faiss
import numpy as np
import pymupdf
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

PDF_DIR = "data/pdfs"
INDEX_PATH = "data/faiss_index.bin"
METADATA_PATH = "data/chunks_metadata.json"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def chunk_text(
    text: str, chunk_size: int = 250, overlap: int = 50
) -> list[str]:
  """Chia văn bản thành các đoạn nhỏ theo số từ (có gối đầu overlap)."""
  if chunk_size <= 0:
    raise ValueError("chunk_size phải lớn hơn 0.")
  if overlap < 0 or overlap >= chunk_size:
    raise ValueError("overlap phải nằm trong khoảng [0, chunk_size).")

  words = text.split()
  if not words:
    return []

  chunks: list[str] = []
  step = chunk_size - overlap
  for i in range(0, len(words), step):
    chunk = " ".join(words[i : i + chunk_size])
    if len(chunk.strip()) > 30:  # Bỏ qua các đoạn quá ngắn/rác
      chunks.append(chunk)
  return chunks


def extract_pdf_chunks(
    source_name: str,
    *,
    pdf_path: str | None = None,
    pdf_bytes: bytes | None = None,
    chunk_size: int = 250,
    overlap: int = 50,
    start_chunk_id: int = 0,
) -> list[dict[str, Any]]:
  """Trích xuất văn bản từng trang PDF và cắt thành các đoạn có metadata."""
  if (pdf_path is None) == (pdf_bytes is None):
    raise ValueError("Cần truyền đúng một trong hai tham số pdf_path hoặc pdf_bytes.")

  doc = (
      pymupdf.open(pdf_path)
      if pdf_path is not None
      else pymupdf.open(stream=pdf_bytes, filetype="pdf")
  )
  chunks: list[dict[str, Any]] = []
  try:
    for page_num in range(len(doc)):
      page_text = doc[page_num].get_text("text")
      # Làm sạch khoảng trắng thừa và dấu gạch nối ngắt dòng
      clean_text = " ".join(page_text.replace("-\n", "").split())
      for c_text in chunk_text(
          clean_text, chunk_size=chunk_size, overlap=overlap
      ):
        chunks.append({
            "chunk_id": start_chunk_id + len(chunks),
            "source": source_name,
            "page": page_num + 1,
            "text": c_text,
        })
  finally:
    doc.close()
  return chunks


def build_index() -> None:
  pdf_files = sorted(glob.glob(os.path.join(PDF_DIR, "*.pdf")))
  if not pdf_files:
    raise FileNotFoundError(
        f"Không tìm thấy file PDF nào trong {PDF_DIR}. Hãy chạy"
        " download_data.py trước!"
    )

  all_chunks: list[dict[str, Any]] = []
  print(f"Đang trích xuất văn bản từ {len(pdf_files)} file PDF...")

  for pdf_path in tqdm(pdf_files):
    filename = os.path.basename(pdf_path)
    all_chunks.extend(
        extract_pdf_chunks(
            filename,
            pdf_path=pdf_path,
            chunk_size=250,
            overlap=50,
            start_chunk_id=len(all_chunks),
        )
    )

  print(
      f"Tổng số đoạn văn (chunks) tạo được: {len(all_chunks)}. Đang tạo"
      " embeddings..."
  )
  embedder = SentenceTransformer(EMBEDDING_MODEL)

  texts = [item["text"] for item in all_chunks]
  # normalize_embeddings=True giúp Inner Product (IndexFlatIP) tương đương Cosine Similarity
  embeddings = embedder.encode(
      texts,
      batch_size=32,
      show_progress_bar=True,
      normalize_embeddings=True,
  )
  embeddings = np.asarray(embeddings, dtype="float32")

  # Khởi tạo FAISS Index và lưu xuống ổ cứng
  dimension = embeddings.shape[1]
  index = faiss.IndexFlatIP(dimension)
  index.add(embeddings)

  faiss.write_index(index, INDEX_PATH)
  with open(METADATA_PATH, "w", encoding="utf-8") as f:
    json.dump(all_chunks, f, ensure_ascii=False, indent=2)

  print(
      f"\nHoàn tất! Đã lưu FAISS index tại '{INDEX_PATH}' ({index.ntotal}"
      " vectors)."
  )


if __name__ == "__main__":
  build_index()
