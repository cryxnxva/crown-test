"""Command-line entry point for the RAG mini-service.

Usage (from the repo root):

    python -m rag_service.main ingest --file <path> [--title <title>] [--source <label>]
    python -m rag_service.main query "your question" [--top-k N] [--json]
    python -m rag_service.main info

main.py owns argument parsing and output formatting; the ingest/query logic
lives in rag_service.pipeline (built in the following steps).

Notes:
- stdout is reconfigured to UTF-8 so Cyrillic output survives pipes/redirects
  on a non-Cyrillic-locale Windows console.
- settings are only read inside command handlers; a malformed RAG_* variable
  cannot break --help.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rag_service.config import get_settings


def _load_pipeline():
    """Import the pipeline lazily so --help and info work without heavy deps."""
    try:
        from rag_service import pipeline  # noqa: PLC0415  (imported on demand)
    except ImportError as exc:
        raise SystemExit(
            "error: rag_service.pipeline is not built yet (expected at this "
            "stage of the project). Install dependencies and re-run."
        ) from exc
    return pipeline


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
    pipeline = _load_pipeline()
    document = pipeline.load_document(
        args.file, title=args.title, source=args.source
    )
    result = pipeline.ingest_document(document)
    print(f"indexed {result['chunks']} chunks for '{result['title']}'")
    return 0


def cmd_query(args: argparse.Namespace) -> int:
    """Answer a question against the indexed knowledge base."""
    settings = get_settings()
    pipeline = _load_pipeline()
    top_k = args.top_k if args.top_k is not None else settings.top_k
    answer = pipeline.answer(args.question, top_k=top_k)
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
