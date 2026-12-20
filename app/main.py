"""
CLI entrypoint for Autonomous Research OS.

Usage:
    python -m app.main index                     # ingest PDFs in data/papers -> build vector index
    python -m app.main ask "What method does the paper use for X?"
    python -m app.main chat                       # interactive REPL with stateful memory (checkpointer)
"""
from __future__ import annotations

import argparse
import sys

from langgraph.checkpoint.memory import MemorySaver

from app.config import logger, settings
from app.graph import compile_app, run_query
from app.ingest import ingest_papers_dir
from app.retriever import build_hybrid_retriever, build_hybrid_retriever_from_disk


def cmd_index(_args: argparse.Namespace) -> None:
    chunks = ingest_papers_dir(settings.papers_dir)
    build_hybrid_retriever(chunks)  # builds + persists the vector store as a side effect
    logger.info("Indexing complete. Vector store persisted to %s", settings.vectorstore_dir)


def _load_retriever():
    chunks = ingest_papers_dir(settings.papers_dir)  # BM25 is rebuilt cheaply in-memory each run
    return build_hybrid_retriever_from_disk(chunks)


def cmd_ask(args: argparse.Namespace) -> None:
    retriever = _load_retriever()
    checkpointer = MemorySaver()
    app = compile_app(retriever, checkpointer=checkpointer)

    result = run_query(app, args.question, thread_id="cli-single-shot")
    _print_result(result)


def cmd_chat(_args: argparse.Namespace) -> None:
    retriever = _load_retriever()
    checkpointer = MemorySaver()
    app = compile_app(retriever, checkpointer=checkpointer)

    print("Autonomous Research OS -- interactive mode. Type 'exit' to quit.\n")
    thread_id = "cli-chat-session"
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue

        result = run_query(app, question, thread_id=thread_id)
        _print_result(result)


def _print_result(result: dict) -> None:
    print("\n" + "=" * 80)
    print("ANSWER:\n")
    print(result.get("generation", "<no generation produced>"))
    print("\nCITATIONS:", ", ".join(result.get("citations", [])) or "none")
    print("EVAL SCORES:", result.get("evaluation_scores", {}))
    print("=" * 80 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous Research OS CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("index", help="Ingest PDFs in data/papers and build the vector index")

    ask_parser = subparsers.add_parser("ask", help="Ask a single question")
    ask_parser.add_argument("question", type=str, help="The question to ask")

    subparsers.add_parser("chat", help="Interactive stateful chat session")

    args = parser.parse_args()

    if args.command == "index":
        cmd_index(args)
    elif args.command == "ask":
        cmd_ask(args)
    elif args.command == "chat":
        cmd_chat(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
