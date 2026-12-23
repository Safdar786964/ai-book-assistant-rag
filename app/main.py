"""Application service entry point for AI Book Assistant.

Supports inspecting PDFs, syncing the ChromaDB index, asking questions from
the terminal, or launching the Streamlit UI.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from app import config
from app.services.agentic_rag import run_agentic_rag
from app.services.embeddings import MissingAPIKeyError
from app.services.evaluator import EvalSampleInput, evaluate_with_ragas
from app.services.pdf_loader import load_books_library
from app.services.rag_pipeline import ask_books, ask_books_advanced
from app.services.text_splitter import split_book_documents
from app.services.vector_store import sync_library


def launch_streamlit(port: int = 8501, headless: bool = False) -> int:
    """Launch the Streamlit web application."""
    app_path = Path(__file__).resolve().parent / "ui" / "streamlit_app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.port",
        str(port),
    ]
    if headless:
        cmd.extend(["--server.headless", "true"])
    return subprocess.call(cmd)


def run_offline_check() -> int:
    """Verify PDF discovery, extraction, OCR warnings, and chunking without API calls."""
    report = load_books_library(config.BOOKS_DIR)
    split_res = split_book_documents(report.all_documents)

    print(f"Books directory: {report.books_dir}")
    print(f"PDFs discovered: {report.discovered_count}")
    print(f"Successfully extracted: {report.succeeded_count}")
    print(f"OCR required (scanned): {report.ocr_required_count}")
    print(f"Partial OCR warnings: {report.partial_ocr_count}")
    print(f"Duplicates skipped: {report.duplicate_count}")
    print(f"Failed PDFs: {report.failed_count}")
    print(f"Total pages read: {report.total_pages}")
    print(
        f"Generated chunks: {split_res.total_chunks} "
        f"(chunk_size={split_res.chunk_size}, chunk_overlap={split_res.chunk_overlap})"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AI Book Assistant CLI & Launcher")
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Run offline PDF discovery, extraction, and chunking check (no API key required).",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Sync books/ with persistent ChromaDB (requires GOOGLE_API_KEY).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild ChromaDB from scratch (use with --sync or --ocr-all).",
    )
    parser.add_argument(
        "--ocr-all",
        action="store_true",
        help="Run sequential local Urdu/English OCR on remaining scanned pages (scope via --book to test one book first).",
    )
    parser.add_argument(
        "--book",
        type=str,
        default=None,
        help="Restrict --sync or --ocr-all to a single book filename/title (e.g. asrar-ul-qadri.pdf).",
    )
    parser.add_argument(
        "--ocr-pages",
        type=int,
        default=None,
        help="Max uncached OCR pages per book for this run (0=cached only, -1=all pages).",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Retry previously failed OCR pages.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Limit CPU worker threads for embeddings/reranking/OCR (default from CPU_THREADS).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override embedding/vector batch size for low-RAM CPU execution.",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Run multilingual Urdu & English evaluation checks against indexed books.",
    )
    parser.add_argument(
        "--eval-ragas",
        action="store_true",
        help="Also compute LLM-based RAGAS metrics during --eval (uses Gemini API calls).",
    )
    parser.add_argument(
        "--ask",
        type=str,
        default=None,
        help="Ask a single question against the indexed books.",
    )
    parser.add_argument(
        "--lang",
        choices=["auto", "english", "urdu"],
        default="auto",
        help="Answer language for --ask (default: auto).",
    )
    parser.add_argument(
        "--mode",
        choices=["standard", "advanced", "agentic"],
        default="agentic",
        help="RAG pipeline mode for --ask (default: agentic).",
    )
    parser.add_argument(
        "--thread",
        type=str,
        default="cli-session",
        help="SQLite conversation thread ID for --mode agentic (default: cli-session).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Streamlit port when launching the UI (default: 8501).",
    )
    args = parser.parse_args(argv)

    if args.threads is not None:
        config.CPU_THREADS = max(1, args.threads)
        config.apply_cpu_resource_limits(threads=config.CPU_THREADS, apply_torch=True)
    if args.batch_size is not None:
        config.EMBED_BATCH_SIZE = max(1, args.batch_size)
        config.CHROMA_ADD_BATCH_SIZE = max(1, args.batch_size)

    if args.inspect:
        return run_offline_check()

    target_books = [args.book] if args.book else None

    if args.ocr_all:
        res = sync_library(
            rebuild=args.rebuild,
            enable_ocr=True,
            ocr_max_pages=-1 if args.ocr_pages is None else args.ocr_pages,
            only_books=target_books,
            retry_failed_ocr=args.retry_failed,
        )
        print(res.status_message)
        for fname, err in res.failed_books:
            print(f"Failed [{fname}]: {err}", file=sys.stderr)
        return 1 if (res.api_key_missing or res.failed_books) else 0

    if args.sync:
        res = sync_library(
            rebuild=args.rebuild,
            ocr_max_pages=args.ocr_pages,
            only_books=target_books,
            retry_failed_ocr=args.retry_failed,
        )
        print(res.status_message)
        for fname, err in res.failed_books:
            print(f"Failed [{fname}]: {err}", file=sys.stderr)
        return 1 if (res.api_key_missing or res.failed_books) else 0

    if args.eval:
        eval_queries = [
            "نور الہدیٰ کے مطابق مرشدِ کامل کی کیا پہچان ہے؟",
            "مرشدِ کامل اور اسمِ اللہ ذات کی کیا اہمیت ہے؟",
            "What does Noor ul Huda say about Murshid-e-Kamil and Ism-e-Allah Zaat?",
            "What does Sultan Bahoo say about Faqr and spiritual poverty?",
        ]
        samples: list[EvalSampleInput] = []
        try:
            for q in eval_queries:
                ans = run_agentic_rag(q, thread_id="cli-eval", save_to_memory=False)
                samples.append(
                    EvalSampleInput(
                        question=q,
                        answer=ans.answer,
                        contexts=[p.content for p in ans.passages],
                    )
                )
        except MissingAPIKeyError as exc:
            print(f"Configuration needed: {exc}", file=sys.stderr)
            return 1

        summary = evaluate_with_ragas(samples, run_ragas=args.eval_ragas)
        print(summary.note)
        print("Offline metrics:", summary.local_scores)
        if summary.ragas_scores:
            print("RAGAS metrics:", summary.ragas_scores)
        return 0

    if args.ask:
        try:
            if args.mode == "agentic":
                ans = run_agentic_rag(
                    args.ask,
                    thread_id=args.thread,
                    response_language=args.lang,
                )
            elif args.mode == "advanced":
                ans = ask_books_advanced(args.ask, response_language=args.lang)
            else:
                ans = ask_books(args.ask, response_language=args.lang)
        except MissingAPIKeyError as exc:
            print(f"Configuration needed: {exc}", file=sys.stderr)
            return 1
        print(ans.answer)
        if getattr(ans, "trace_steps", None):
            print("\nAgent Trace:")
            for step_line in ans.trace_steps:
                print(f"  {step_line}")
        print("\nSources:")
        for idx, p in enumerate(ans.passages, start=1):
            print(f"[{idx}] {p.book_name} (Page {p.page_number}) - {p.source}")
        return 0

    return launch_streamlit(port=args.port)


if __name__ == "__main__":
    raise SystemExit(main())
