import os
import unittest
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import patch

from app.cli import ensure_model, parse_args, run_query
from app.config import AppConfig
from app.constants import (
    ASSISTANT_IDENTITY,
    BYTES_PER_UNIT,
    EXIT_SUCCESS,
)
from app.ui import PullProgress, format_bytes

FAKE_PROGRESS_COMPLETED = 1
FAKE_PROGRESS_DEFAULT_COUNT = 0
FAKE_PROGRESS_TOTAL = 1


class FakeOllamaClient:
    """Minimal fake for testing model setup without calling Ollama."""

    def __init__(self, has_model: bool) -> None:
        self.model = "test-model"
        self._has_model = has_model
        self.pull_count = FAKE_PROGRESS_DEFAULT_COUNT

    def has_model(self) -> bool:
        return self._has_model

    def pull_model(self, on_progress: Callable[[int, int], None] | None = None) -> None:
        self.pull_count += FAKE_PROGRESS_TOTAL
        if on_progress:
            on_progress(FAKE_PROGRESS_COMPLETED, FAKE_PROGRESS_TOTAL)
        self._has_model = True


class FailingRetriever:
    """Retriever that fails if an identity question is not short-circuited."""

    def search(self, query: str, top_k: int):
        raise AssertionError("Identity questions should not call retrieval.")


class FailingGenerator:
    """Answer client that fails if an identity question reaches generation."""

    def answer(self, question: str, results: list):
        raise AssertionError("Identity questions should not call Ollama.")


class TestEnsureModel(unittest.TestCase):
    def test_skips_pull_when_model_exists(self) -> None:
        client = FakeOllamaClient(has_model=True)

        ensure_model(client)  # type: ignore[arg-type]

        self.assertEqual(client.pull_count, FAKE_PROGRESS_DEFAULT_COUNT)

    def test_pulls_missing_model(self) -> None:
        client = FakeOllamaClient(has_model=False)

        with redirect_stderr(StringIO()):
            ensure_model(client)  # type: ignore[arg-type]

        self.assertEqual(client.pull_count, FAKE_PROGRESS_TOTAL)
        self.assertTrue(client.has_model())


class TestProgressHelpers(unittest.TestCase):
    def test_format_bytes_uses_human_readable_units(self) -> None:
        self.assertEqual(format_bytes(BYTES_PER_UNIT), "1.0 KB")

    def test_pull_progress_is_callable(self) -> None:
        progress = PullProgress("test-model")

        with redirect_stderr(StringIO()):
            progress(FAKE_PROGRESS_COMPLETED, FAKE_PROGRESS_TOTAL)


class TestParseArgs(unittest.TestCase):
    def test_model_defaults_from_environment(self) -> None:
        with patch.dict(os.environ, {"OLLAMA_MODEL": "env-model"}, clear=True):
            args = parse_args(AppConfig.from_env(), [])

        self.assertEqual(args.model, "env-model")

    def test_model_can_be_passed_as_argument_without_environment(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            args = parse_args(AppConfig.from_env(), ["--model", "arg-model"])

        self.assertEqual(args.model, "arg-model")

    def test_model_is_required_without_environment_or_argument(self) -> None:
        with patch.dict(os.environ, {}, clear=True), redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(AppConfig.from_env(), [])


class TestRunQuery(unittest.TestCase):
    def test_identity_question_bypasses_retrieval_and_generation(self) -> None:
        stream = StringIO()

        with redirect_stdout(stream):
            exit_code = run_query(
                "Who are you?",
                FailingRetriever(),  # type: ignore[arg-type]
                FailingGenerator(),  # type: ignore[arg-type]
                top_k=1,
            )

        self.assertEqual(exit_code, EXIT_SUCCESS)
        self.assertIn(ASSISTANT_IDENTITY, stream.getvalue())
