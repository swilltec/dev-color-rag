from collections.abc import Iterator
import unittest
from unittest.mock import patch

from app.llm import OllamaClient, build_prompt, is_identity_question
from app.models import FAQEntry, RetrievalResult

FAQ_EVENTS_ID = 5
FAKE_SCORE = 0.91


class FakeGenerateResponse:
    """Small context manager fake for the streaming Ollama generate API."""

    def __enter__(self) -> "FakeGenerateResponse":
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_lines(self) -> Iterator[bytes]:
        return iter([b'{"response":"ok"}'])


class TestPrompt(unittest.TestCase):
    def test_build_prompt_includes_retrieved_context(self) -> None:
        """The generated prompt should pass retrieved FAQ content to Ollama."""
        result = RetrievalResult(
            entry=FAQEntry(
                id=FAQ_EVENTS_ID,
                question="Which cities host events?",
                answer="San Francisco, New York, Atlanta, and Seattle.",
            ),
            score=FAKE_SCORE,
        )

        prompt = build_prompt("Where is /dev/color located?", [result])

        self.assertIn("Context entry:", prompt)
        self.assertNotIn("[FAQ 5]", prompt)
        self.assertNotIn("score=0.910", prompt)
        self.assertIn("Which cities host events?", prompt)
        self.assertIn("San Francisco, New York, Atlanta, and Seattle.", prompt)
        self.assertIn("Where is /dev/color located?", prompt)

    def test_build_prompt_instructs_model_not_to_hallucinate(self) -> None:
        """The prompt should constrain answers to the supplied FAQ context."""
        prompt = build_prompt("Unknown question?", [])

        self.assertIn("FAQ context", prompt)
        self.assertIn("does not contain enough information", prompt)
        self.assertIn("Do not invent facts", prompt)

    def test_build_prompt_allows_grounded_inference(self) -> None:
        """The prompt should allow synthesis when the answer follows from context."""
        prompt = build_prompt("How can /dev/color help me develop my career?", [])

        self.assertIn("Treat the retrieved entries as one combined knowledge base", prompt)
        self.assertIn("Make practical, grounded inferences", prompt)
        self.assertIn("support career development", prompt)
        self.assertIn("Translate user wording", prompt)
        self.assertIn("Do not invent facts or use outside knowledge", prompt)

    def test_build_prompt_does_not_invite_identity_confusion(self) -> None:
        """Questions about /dev/color should not be confused with the assistant."""
        prompt = build_prompt("Who are you?", [])

        self.assertNotIn("If asked who or what you are", prompt)
        self.assertIn("question is explicitly about the assistant itself", prompt)
        self.assertIn("Do not mention internal context labels", prompt)

    def test_identity_detection_is_narrow(self) -> None:
        self.assertTrue(is_identity_question("Who are you?"))
        self.assertTrue(is_identity_question("What is this chatbot?"))
        self.assertFalse(is_identity_question("What is /dev/color?"))


class TestOllamaClient(unittest.TestCase):
    def test_answer_sends_keep_alive_to_ollama(self) -> None:
        client = OllamaClient(
            base_url="http://ollama.test",
            model="test-model",
            keep_alive="30m",
        )

        with patch(
            "app.llm.requests.post",
            return_value=FakeGenerateResponse(),
        ) as post:
            tokens = list(client.answer("Question?", []))

        self.assertEqual(tokens, ["ok"])
        self.assertEqual(post.call_args.kwargs["json"]["keep_alive"], "30m")

    def test_answer_sends_default_keep_alive_to_ollama(self) -> None:
        client = OllamaClient(
            base_url="http://ollama.test",
            model="test-model",
        )

        with patch(
            "app.llm.requests.post",
            return_value=FakeGenerateResponse(),
        ) as post:
            list(client.answer("Question?", []))

        self.assertEqual(post.call_args.kwargs["json"]["keep_alive"], -1)

    def test_load_model_sends_load_only_request_and_keep_alive(self) -> None:
        client = OllamaClient(
            base_url="http://ollama.test",
            model="test-model",
        )

        with patch(
            "app.llm.requests.post",
            return_value=FakeGenerateResponse(),
        ) as post:
            client.load_model()

        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "test-model")
        self.assertIs(payload["stream"], False)
        self.assertNotIn("prompt", payload)
        self.assertEqual(payload["keep_alive"], -1)
