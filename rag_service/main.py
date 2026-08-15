"""Entry point for the RAG mini-service: CLI commands and the HTTP API.

CLI (run from the repo root):

    python -m rag_service.main ingest --file <path> [--title <title>] [--source <label>]
    python -m rag_service.main query "your question" [--top-k N] [--json]
    python -m rag_service.main info

HTTP API (start with ``uvicorn rag_service.main:app --port 8000``):

    GET  /health    liveness: status, model and store configuration
    POST /upload    multipart form: ``file`` plus optional ``title``/``source``
    POST /ask       JSON body: ``{"question": "...", "top_k": 4}``

Every key stage is logged through the ``rag_service`` logger at INFO level:
received uploads (name, size), indexing results (chunk count) and the ask
latency together with the number of sources used.

Notes:
- stdout is reconfigured to UTF-8 so Cyrillic output survives pipes/redirects
  on a non-Cyrillic-locale Windows console.
- settings are read inside handlers only; a malformed RAG_* variable degrades
  ``/health`` instead of breaking ``--help``.
- the embedding model and vector store are lazy: the first /upload or /ask
  pays the cold-start cost of loading the model; later requests reuse it.
- uploads are capped at ``MAX_UPLOAD_BYTES``; larger files are rejected with
  413 before their content is read into memory.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field, ValidationError

from rag_service.chunker import Chunker
from rag_service.config import get_settings
from rag_service.embeddings import EmbeddingProvider
from rag_service.llm import LLMProvider, get_llm_provider
from rag_service.pipeline import (
    answer as pipeline_answer,
    ingest_document,
    load_document,
)
from rag_service.schemas import Answer, Document
from rag_service.vector_store import VectorStore

logger = logging.getLogger("rag_service")


def _configure_logging() -> None:
    """Attach a single timestamped console handler to the service logger."""
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(name)s: %(message)s"
            )
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False


_configure_logging()

#: Hard cap on a single uploaded document. Content is bounded by a read limit,
#: so a lying chunked-transfer client still gets rejected at the cap.
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

#: Headroom for the Content-Length pre-check: multipart framing adds bytes on
#: top of the bare file size, and the bounded read is the authoritative gate.
_UPLOAD_DECLARED_HEADROOM = 2 * 1024 * 1024


@dataclass
class PipelineComponents:
    """Concrete pipeline components bound to one request.

    Built by :func:`get_components` and injectable through FastAPI's
    ``Depends``; tests override the factory to avoid loading the real model.
    """

    chunker: Chunker
    embeddings: EmbeddingProvider
    store: VectorStore
    llm: LLMProvider


@lru_cache(maxsize=1)
def get_store() -> VectorStore:
    """Return the process-wide vector store (one Chroma client per server)."""
    return VectorStore()


def get_components() -> PipelineComponents:
    """Assemble the production pipeline components (lazy-heavy on first use)."""
    settings = get_settings()
    return PipelineComponents(
        chunker=Chunker(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ),
        embeddings=EmbeddingProvider.get(),
        store=get_store(),
        llm=get_llm_provider(),
    )


app = FastAPI(title="RAG Mini-Service", version="0.1.0")


class HealthResponse(BaseModel):
    """Liveness payload; never touches the store or the model."""

    status: str
    embedding_model: str
    store: str
    llm_provider: str


class UploadResponse(BaseModel):
    """Result of indexing one uploaded document."""

    document_id: str
    title: str
    source: str | None = None
    chunks: int = Field(ge=0)


class AskRequest(BaseModel):
    """Question submitted to the knowledge base."""

    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1)


class AskResponse(Answer):
    """Answer plus the retrieval/answer latency in milliseconds."""

    elapsed_ms: float = Field(ge=0)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        settings = get_settings()
    except ValidationError:
        # A typo in RAG_* must not kill the liveness probe.
        return HealthResponse(
            status="degraded",
            embedding_model="unknown",
            store="unknown",
            llm_provider="unknown",
        )
    return HealthResponse(
        status="ok",
        embedding_model=settings.embedding_model,
        store=str(settings.chroma_path.name),
        llm_provider=settings.llm_provider,
    )


@app.post("/upload", response_model=UploadResponse)
def upload(
    request: Request,
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    source: str | None = Form(default=None),
    components: PipelineComponents = Depends(get_components),
) -> UploadResponse:
    declared = request.headers.get("content-length")
    if (
        declared
        and declared.isdigit()
        and int(declared) > MAX_UPLOAD_BYTES + _UPLOAD_DECLARED_HEADROOM
    ):
        raise HTTPException(status_code=413, detail="file too large")
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file too large")
    logger.info(
        "upload received: name=%r size=%d bytes",
        (file.filename or "")[:80],
        len(raw),
    )
    try:
        content = _decode_upload(raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not content.strip():
        raise HTTPException(status_code=400, detail="file is empty")
    document = Document(
        title=title or Path(file.filename or "document.txt").stem,
        content=content,
        source=source or file.filename,
    )
    result = ingest_document(
        document,
        chunker=components.chunker,
        embeddings=components.embeddings,
        store=components.store,
    )
    logger.info(
        "document indexed: title=%r document_id=%s chunks=%d",
        result["title"][:80],
        result["document_id"],
        result["chunks"],
    )
    return UploadResponse(**result, source=document.source)


@app.post("/ask", response_model=AskResponse)
def ask(
    request: AskRequest,
    components: PipelineComponents = Depends(get_components),
) -> AskResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question must not be empty")
    started = time.perf_counter()
    result = pipeline_answer(
        question,
        top_k=request.top_k,
        embeddings=components.embeddings,
        store=components.store,
        llm=components.llm,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    confidence = (
        f"{result.confidence:.3f}"
        if result.confidence is not None
        else "n/a"
    )
    logger.info(
        "ask: question=%r elapsed_ms=%.1f sources=%d confidence=%s",
        question[:200],
        elapsed_ms,
        len(result.sources),
        confidence,
    )
    return AskResponse(
        **result.model_dump(), elapsed_ms=round(elapsed_ms, 1)
    )


def _decode_upload(raw: bytes) -> str:
    """Decode an uploaded text file; raises ValueError when it is not text."""
    if b"\x00" in raw:
        raise ValueError("file is not a text file")
    for encoding in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError("cannot decode file: expected UTF-8 or cp1251 text")


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI with the ingest/query/info subcommands."""
    parser = argparse.ArgumentParser(
        prog="rag_service",
        description="RAG mini-service: index documents and answer questions "
        "from a knowledge base.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", help="index a text document")
    ingest.add_argument(
        "--file", "-f", type=Path, required=True,
        help="path to the .txt document",
    )
    ingest.add_argument(
        "--title",
        help="document title (default: the file name)",
    )
    ingest.add_argument(
        "--source",
        help="source label stored in the chunk metadata",
    )

    query = sub.add_parser("query", help="ask a question against the knowledge base")
    query.add_argument("question", help="the question text")
    query.add_argument(
        "--top-k", type=int, default=None,
        help="number of chunks to retrieve (default: from config)",
    )
    query.add_argument(
        "--json", action="store_true",
        help="print the full Answer object as JSON",
    )

    sub.add_parser("info", help="print effective configuration and environment status")

    return parser


def cmd_info(_args: argparse.Namespace) -> int:
    """Print the effective config and whether heavy dependencies are present."""
    settings = get_settings()
    # SecretStr is masked by model_dump anyway; exclude is defense in depth.
    public = settings.model_dump(exclude={"openai_api_key"})
    print(f"config: {public}")
    print(f"openai_api_key: {'***' if settings.has_openai_key else None}")
    for module_name in ("chromadb", "sentence_transformers"):
        try:
            __import__(module_name)
        except ImportError:
            print(f"dependency {module_name}: not installed")
        else:
            print(f"dependency {module_name}: ok")
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    """Load a document from disk and index it into the vector store."""
    if not args.file.is_file():
        print(f"error: file not found: {args.file}", file=sys.stderr)
        return 2
    document = load_document(
        args.file, title=args.title, source=args.source
    )
    result = ingest_document(document)
    print(f"indexed {result['chunks']} chunks for '{result['title']}'")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    """Answer a question against the indexed knowledge base."""
    settings = get_settings()
    top_k = args.top_k if args.top_k is not None else settings.top_k
    answer = pipeline_answer(args.question, top_k=top_k)
    if args.json:
        print(answer.model_dump_json(indent=2, ensure_ascii=False))
        return 0
    print(f"Q: {answer.question}\n")
    print(f"A: {answer.answer}\n")
    print("Sources:")
    for src in answer.sources:
        preview = src.text[:140].replace("\n", " ")
        print(f"  [{src.score:.3f}] ({src.document_id}) {preview}...")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch a parsed CLI invocation to the matching handler."""
    # Windows uses cp1252/cp866 for pipes; force UTF-8 so Russian text is safe.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, OSError, ValueError):
            pass
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {"info": cmd_info, "ingest": cmd_ingest, "query": cmd_query}
    try:
        return handlers[args.command](args)
    except Exception as exc:  # user-facing error, not a traceback dump
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
