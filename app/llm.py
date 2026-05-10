"""Ollama client and prompt construction for grounded answer generation."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator

import requests

from app.constants import (
    DEFAULT_OLLAMA_HOST,
    DEFAULT_OLLAMA_KEEP_ALIVE,
    DEFAULT_REQUEST_TIMEOUT_SECONDS,
    GENERATION_TEMPERATURE,
    GENERATION_TOP_P,
    IDENTITY_QUESTIONS,
    INSUFFICIENT_CONTEXT_MESSAGE,
    OLLAMA_PROGRESS_DEFAULT_BYTES,
    OLLAMA_TAGS_TIMEOUT_SECONDS,
)
from app.models import RetrievalResult


class OllamaClient:
    """Small HTTP client for the Ollama API used by the CLI."""

    def __init__(
        self,
        model: str,
        base_url: str = DEFAULT_OLLAMA_HOST,
        keep_alive: str | int = DEFAULT_OLLAMA_KEEP_ALIVE,
        timeout: int = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.keep_alive = keep_alive
        self.timeout = timeout

    def has_model(self) -> bool:
        """Return whether the configured model is already available locally."""
        response = requests.get(
            f"{self.base_url}/api/tags", timeout=OLLAMA_TAGS_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        models = response.json().get("models", [])
        model_names = {str(model.get("name", "")) for model in models}
        return self.model in model_names

    def pull_model(self, on_progress: Callable[[int, int], None] | None = None) -> None:
        """Pull the configured model into the local Ollama instance."""
        with requests.post(
            f"{self.base_url}/api/pull",
            json={"name": self.model, "stream": True},
            timeout=None,
            stream=True,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                total = data.get("total", OLLAMA_PROGRESS_DEFAULT_BYTES)
                completed = data.get("completed", OLLAMA_PROGRESS_DEFAULT_BYTES)
                if on_progress and total:
                    on_progress(completed, total)

    def load_model(self) -> None:
        """Load the configured model into Ollama without generating an answer."""
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "stream": False,
                "keep_alive": self.keep_alive,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()

    def answer(self, question: str, results: list[RetrievalResult]) -> Iterator[str]:
        """Stream answer tokens from Ollama for the given question and context."""
        with requests.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": build_prompt(question, results),
                "stream": True,
                "keep_alive": self.keep_alive,
                "options": {
                    "temperature": GENERATION_TEMPERATURE,
                    "top_p": GENERATION_TOP_P,
                },
            },
            timeout=self.timeout,
            stream=True,
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                token = data.get("response", "")
                if token:
                    yield token


def is_identity_question(question: str) -> bool:
    """Return whether the user is asking about the assistant itself."""
    normalized = question.strip().lower().rstrip("?.!")
    return normalized in IDENTITY_QUESTIONS


def build_prompt(question: str, results: list[RetrievalResult]) -> str:
    """Build the grounded prompt sent to Ollama."""
    context = "\n\n".join(
        f"Context entry:\n{result.entry.text}"
        for result in results
    )

    return f"""You are a helpful assistant that answers questions about /dev/color, \
a community supporting Black technologists.

Use the FAQ context below to answer the question. Guidelines:
- Make practical, grounded inferences when they follow from the context. For \
example, if the context says /dev/color offers mentorship, squads, networking, \
career resources, events, and members reported promotions or increased \
compensation, you may explain that these can support career development.
- Treat the retrieved entries as one combined knowledge base, not as isolated \
FAQ pairs.
- Combine facts across all context entries when needed for a complete answer.
- Translate user wording to the closest supported meaning in the context before \
answering, as long as the answer is still grounded in the retrieved facts.
- Use any fact, figure, name, place, or detail found anywhere in the context, \
regardless of how the original FAQ entry frames it.
- Do not invent facts or use outside knowledge.
- Do not answer with the assistant identity unless the question is explicitly \
about the assistant itself.
- Do not mention internal context labels unless the user asks for sources.
- If the context contains no relevant information, respond only with: \
"{INSUFFICIENT_CONTEXT_MESSAGE}"

FAQ context:
{context}

Question: {question}
Answer:"""
