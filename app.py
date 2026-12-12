from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Any
import webbrowser

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles
import uvicorn

from src.ingest import extract_pdf_chunks
from src.pipeline import RAGPipeline

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
PDF_DIR = BASE_DIR / "data" / "pdfs"
SAMPLES_PATH = BASE_DIR / "data" / "test_50_questions.json"
METADATA_PATH = BASE_DIR / "data" / "chunks_metadata.json"

SHOWCASE_QUESTIONS = (
    "How big is the ANTISCAM dataset?",
    "Which NER dataset do they use?",
    "What languages does the new dataset contain?",
    "what eeg features were used?",
)


def _load_initial_metadata_summary() -> tuple[list[str], int]:
  """Read initial document names and chunk count before models finish loading."""
  if not METADATA_PATH.is_file():
    return [], 0
  try:
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
      chunks: list[dict[str, Any]] = json.load(f)
    docs = sorted({str(c["source"]) for c in chunks if "source" in c})
    return docs, len(chunks)
  except Exception:
    return [], 0


def load_sample_questions(
    path: Path = SAMPLES_PATH,
) -> list[dict[str, str]]:
  """Load up to four concise, distinct-document sample questions."""
  if not path.is_file():
    return []

  with open(path, "r", encoding="utf-8") as f:
    items: list[dict[str, Any]] = json.load(f)

  by_question = {item["question"].strip(): item for item in items}
  chosen: list[dict[str, Any]] = []
  seen_files: set[str] = set()

  for q in SHOWCASE_QUESTIONS:
    match = by_question.get(q)
    if match and match["pdf_file"] not in seen_files:
      chosen.append(match)
      seen_files.add(match["pdf_file"])

  if len(chosen) < 4:
    for item in items:
      if item["pdf_file"] not in seen_files:
        chosen.append(item)
        seen_files.add(item["pdf_file"])
      if len(chosen) == 4:
        break

  samples: list[dict[str, str]] = []
  for item in chosen:
    raw_q = item["question"].strip()
    label = raw_q[0].upper() + raw_q[1:] if raw_q else raw_q
    label = label.replace(" eeg ", " EEG ")
    samples.append({
        "label": label,
        "question": raw_q,
        "pdf_file": item["pdf_file"],
    })
  return samples


class PipelineManager:
  """Manages lazy/background RAGPipeline initialization and thread-safe ops."""

  def __init__(self) -> None:
    self.pipeline: RAGPipeline | None = None
    self.loading: bool = False
    self.error: str | None = None
    self._init_lock = threading.Lock()
    self.op_lock = threading.Lock()
    self._ready_event = threading.Event()
    self._initial_docs, self._initial_chunks = _load_initial_metadata_summary()
    self._samples = load_sample_questions()

  def start_background_load(self) -> None:
    """Start background pipeline loading once if not already started."""
    with self._init_lock:
      if self.pipeline is not None or self.loading:
        return
      self.loading = True
      self.error = None
      self._ready_event.clear()
      thread = threading.Thread(target=self._load_worker, daemon=True)
      thread.start()

  def _load_worker(self) -> None:
    try:
      pipeline = RAGPipeline()
      with self._init_lock:
        self.pipeline = pipeline
        self.error = None
    except Exception as exc:
      with self._init_lock:
        self.error = str(exc)
    finally:
      with self._init_lock:
        self.loading = False
      self._ready_event.set()

  def ensure_loaded(self) -> RAGPipeline:
    """Block until the pipeline is ready (starts loading if needed)."""
    if self.pipeline is not None:
      return self.pipeline
    self.start_background_load()
    self._ready_event.wait()
    if self.pipeline is None:
      raise RuntimeError(self.error or "Failed to load RAG pipeline.")
    return self.pipeline

  def get_documents_payload(self) -> tuple[list[dict[str, Any]], int]:
    """Return sorted indexed document descriptors and total chunk count."""
    if self.pipeline is not None:
      with self.op_lock:
        chunks = self.pipeline.retriever.chunks
        doc_names = sorted({str(c["source"]) for c in chunks})
        chunk_count = len(chunks)
    else:
      doc_names = self._initial_docs
      chunk_count = self._initial_chunks

    docs = [
        {"name": name, "has_pdf": _has_local_pdf(name)} for name in doc_names
    ]
    return docs, chunk_count


def _has_local_pdf(filename: str) -> bool:
  safe_name = os.path.basename(filename)
  if safe_name != filename:
    return False
  candidate = (PDF_DIR / safe_name).resolve()
  return candidate.parent == PDF_DIR.resolve() and candidate.is_file()


manager = PipelineManager()


def _ask_sync(
    question: str, top_k: int, use_reranker: bool, lang: str
) -> dict[str, Any]:
  rag = manager.ensure_loaded()
  with manager.op_lock:
    start_t = time.time()
    result = rag.ask(
        question, top_k=top_k, use_reranker=use_reranker, lang=lang
    )
    elapsed = time.time() - start_t

  formatted_chunks = []
  for c in result.get("chunks", []):
    item: dict[str, Any] = {
        "source": c["source"],
        "page": c["page"],
        "text": c["text"],
        "has_pdf": _has_local_pdf(str(c["source"])),
    }
    if "rerank_score" in c:
      item["rerank_score"] = float(c["rerank_score"])
    if "retrieval_score" in c:
      item["retrieval_score"] = float(c["retrieval_score"])
    formatted_chunks.append(item)

  return {
      "answer": result["answer"],
      "elapsed": elapsed,
      "use_reranker": use_reranker,
      "chunks": formatted_chunks,
  }


def _index_pdfs_sync(
    file_entries: list[tuple[str, bytes]],
) -> dict[str, Any]:
  rag = manager.ensure_loaded()
  parsed_chunks: list[dict[str, Any]] = []

  for filename, raw_bytes in file_entries:
    parsed_chunks.extend(
        extract_pdf_chunks(
            filename,
            pdf_bytes=raw_bytes,
            chunk_size=250,
            overlap=50,
        )
    )

  if parsed_chunks:
    with manager.op_lock:
      rag.retriever.add_chunks(parsed_chunks)

  docs, chunk_count = manager.get_documents_payload()
  return {
      "added_chunks": len(parsed_chunks),
      "file_count": len(file_entries),
      "doc_count": len(docs),
      "chunk_count": chunk_count,
      "documents": docs,
  }


async def index_page(_request: Request) -> FileResponse:
  return FileResponse(WEB_DIR / "index.html")


async def api_status(_request: Request) -> JSONResponse:
  docs, chunk_count = manager.get_documents_payload()
  return JSONResponse(
      {
          "ready": manager.pipeline is not None,
          "loading": manager.loading,
          "error": manager.error,
          "doc_count": len(docs),
          "chunk_count": chunk_count,
          "documents": docs,
          "samples": manager._samples,
      },
      headers={"Cache-Control": "no-store"},
  )


async def api_ask(request: Request) -> JSONResponse:
  try:
    payload = await request.json()
  except Exception:
    return JSONResponse({"error": "Invalid JSON body."}, status_code=400)

  question = str(payload.get("question", "")).strip()
  if not question:
    return JSONResponse({"error": "Question cannot be empty."}, status_code=400)

  try:
    top_k = max(1, min(5, int(payload.get("top_k", 3))))
  except (TypeError, ValueError):
    top_k = 3

  use_reranker = bool(payload.get("use_reranker", True))
  lang = "vi" if payload.get("lang") == "vi" else "en"

  try:
    data = await run_in_threadpool(
        _ask_sync, question, top_k, use_reranker, lang
    )
    return JSONResponse(data)
  except Exception as exc:
    return JSONResponse({"error": str(exc)}, status_code=500)


async def api_upload(request: Request) -> JSONResponse:
  try:
    form = await request.form()
  except Exception:
    return JSONResponse(
        {"error": "Invalid multipart form upload."}, status_code=400
    )

  raw_items = form.getlist("files")
  file_entries: list[tuple[str, bytes]] = []
  for item in raw_items:
    if hasattr(item, "read") and hasattr(item, "filename"):
      filename = os.path.basename(str(item.filename or "document.pdf"))
      if not filename.lower().endswith(".pdf"):
        return JSONResponse(
            {"error": f"Unsupported file type: {filename}. Only PDF allowed."},
            status_code=400,
        )
      raw_bytes = await item.read()
      if raw_bytes:
        file_entries.append((filename, raw_bytes))

  if not file_entries:
    return JSONResponse(
        {"error": "Please attach at least one non-empty PDF file."},
        status_code=400,
    )

  try:
    data = await run_in_threadpool(_index_pdfs_sync, file_entries)
    return JSONResponse(data)
  except Exception as exc:
    return JSONResponse({"error": str(exc)}, status_code=500)


async def serve_pdf(request: Request) -> FileResponse | JSONResponse:
  filename = request.path_params.get("filename", "")
  safe_name = os.path.basename(str(filename))
  if not _has_local_pdf(safe_name):
    return JSONResponse({"error": "PDF not found."}, status_code=404)
  return FileResponse(
      PDF_DIR / safe_name,
      media_type="application/pdf",
      filename=safe_name,
      content_disposition_type="inline",
  )


@contextlib.asynccontextmanager
async def lifespan(_app: Starlette):
  manager.start_background_load()
  yield


app = Starlette(
    routes=[
        Route("/", index_page, methods=["GET"]),
        Route("/api/status", api_status, methods=["GET"]),
        Route("/api/ask", api_ask, methods=["POST"]),
        Route("/api/upload", api_upload, methods=["POST"]),
        Route("/pdfs/{filename:str}", serve_pdf, methods=["GET"]),
        Mount("/static", app=StaticFiles(directory=str(WEB_DIR)), name="static"),
    ],
    lifespan=lifespan,
)


def main() -> None:
  parser = argparse.ArgumentParser(description="Run RAG Document Chat web server.")
  parser.add_argument("--host", default="127.0.0.1")
  parser.add_argument("--port", type=int, default=8000)
  parser.add_argument(
      "--no-browser",
      action="store_true",
      help="Do not automatically open the default browser.",
  )
  args = parser.parse_args()

  if not args.no_browser:
    url = f"http://{args.host}:{args.port}"
    threading.Timer(1.2, lambda: webbrowser.open(url)).start()

  uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
  main()
