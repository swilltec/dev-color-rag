"""Command-line interface for the local /dev/color RAG chatbot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import requests

from app.config import AppConfig, configure_logging, logger, parse_keep_alive
from app.constants import (
    ASSISTANT_IDENTITY,
    EXIT_COMMANDS,
    EXIT_FAILURE,
    EXIT_KEYBOARD_INTERRUPT,
    EXIT_SUCCESS,
    ENV_OLLAMA_MODEL,
    INDEXING_STATUS,
    MODEL_LOAD_STATUS,
    RETRIEVING_STATUS,
    THINKING_STATUS,
)
from app.corpus import load_faq_entries
from app.llm import OllamaClient, is_identity_question
from app.retriever import EmbeddingRetriever
from app.ui import (
    PullProgress,
    StatusLine,
    clear_on_first_token,
    print_answer,
    print_greeting,
    question_prompt,
)


def parse_args(config: AppConfig, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags and optional one-shot question."""
    parser = argparse.ArgumentParser(
        description="Fully local CLI RAG over the /dev/color FAQ corpus."
    )
    parser.add_argument("question", nargs="?", help="Question to answer.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=config.top_k,
        help="Number of FAQ entries to retrieve.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv(ENV_OLLAMA_MODEL),
        help="Ollama model name to use. Defaults to OLLAMA_MODEL.",
    )
    parser.add_argument(
        "--embedding-model",
        default=config.embedding_model,
        help="Sentence Transformers embedding model.",
    )
    parser.add_argument(
        "--ollama-url",
        default=config.ollama_url,
        help="Ollama base URL. Use http://localhost:11434 outside Docker.",
    )
    parser.add_argument(
        "--corpus-path",
        default=config.corpus_path,
        help="Path to the FAQ corpus file.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=config.request_timeout,
        help="Ollama request timeout in seconds.",
    )
    parser.add_argument(
        "--keep-alive",
        default=config.ollama_keep_alive,
        type=parse_keep_alive,
        help="How long Ollama should keep the model loaded after a response.",
    )
    args = parser.parse_args(argv)
    if not args.model:
        parser.error("Ollama model required: set OLLAMA_MODEL or pass --model.")
    return args


def ensure_model(llm: OllamaClient) -> None:
    """Ensure the configured Ollama model is available before chatting."""
    logger.info("Checking Ollama model: %s", llm.model)
    if llm.has_model():
        return

    # Pulling can stream many progress events, so PullProgress rewrites one
    # terminal line instead of printing a new line for every Ollama update.
    progress = PullProgress(llm.model)
    try:
        llm.pull_model(on_progress=progress)
    finally:
        progress.finish()

    if llm.has_model():
        logger.info("Pulled Ollama model: %s", llm.model)


def run_interactive(
    retriever: EmbeddingRetriever,
    llm: OllamaClient,
    top_k: int,
) -> int:
    """Read questions from stdin until the user exits."""
    print_greeting()
    while True:
        question = input(question_prompt()).strip()

        if question.lower() in EXIT_COMMANDS:
            return EXIT_SUCCESS
        if not question:
            continue

        run_query(question, retriever, llm, top_k)


def run_query(
    question: str,
    retriever: EmbeddingRetriever,
    llm: OllamaClient,
    top_k: int,
) -> int:
    """Retrieve relevant FAQ entries and print the generated answer."""
    if is_identity_question(question):
        print_answer(iter([ASSISTANT_IDENTITY]))
        return EXIT_SUCCESS

    status = StatusLine()
    try:
        status.show(RETRIEVING_STATUS)
        results = retriever.search(question, top_k=top_k)
        status.show(THINKING_STATUS)
        tokens = llm.answer(question, results)
    except Exception:
        status.clear()
        raise

    # Ollama streams tokens; clearing on the first token keeps progress text
    # visible while the request is waiting, then gives the answer a clean line.
    print_answer(clear_on_first_token(tokens, status))
    return EXIT_SUCCESS


def main() -> int:
    """Run the CLI application and return a process exit code."""
    configure_logging()
    config = AppConfig.from_env()
    args = parse_args(config)

    try:
        llm = OllamaClient(
            base_url=args.ollama_url,
            model=args.model,
            keep_alive=args.keep_alive,
            timeout=args.timeout,
        )
        ensure_model(llm)

        # Preload the model so the first answer avoids cold-start latency.
        logger.info(MODEL_LOAD_STATUS)
        llm.load_model()

        # Parse the FAQ and cache embeddings next to the corpus. The cache key
        # includes corpus text and embedding model, so stale embeddings rebuild.
        logger.info(INDEXING_STATUS)
        entries = load_faq_entries(args.corpus_path)
        corpus_path = Path(args.corpus_path)
        cache_path = corpus_path.parent / (corpus_path.stem + ".embeddings.npz")
        retriever = EmbeddingRetriever(
            entries,
            model_name=args.embedding_model,
            cache_path=cache_path,
        )

        # A positional question runs one query and exits; otherwise we keep a
        # simple interactive prompt open until the user types an exit command.
        if args.question:
            return run_query(args.question, retriever, llm, args.top_k)

        return run_interactive(retriever, llm, args.top_k)
    except KeyboardInterrupt:
        logger.info("Exiting.")
        return EXIT_KEYBOARD_INTERRUPT
    except requests.ConnectionError:
        logger.error(
            "Could not connect to Ollama. Start it with `docker compose up -d ollama` "
            "or run through Docker Compose with `make start`."
        )
        return EXIT_FAILURE
    except requests.HTTPError as exc:
        logger.error("Ollama request failed: %s", exc)
        return EXIT_FAILURE
    except json.JSONDecodeError as exc:
        logger.error("Ollama returned invalid JSON: %s", exc)
        return EXIT_FAILURE
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return EXIT_FAILURE
    except OSError as exc:
        logger.error("I/O error: %s", exc)
        return EXIT_FAILURE


if __name__ == "__main__":
    raise SystemExit(main())
