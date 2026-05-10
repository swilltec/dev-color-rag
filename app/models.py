"""Shared data models for FAQ retrieval and prompting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FAQEntry:
    """One question-and-answer entry from the FAQ corpus."""

    id: int
    question: str
    answer: str

    @property
    def text(self) -> str:
        """Return the entry as context text for embedding and prompting."""
        return f"Question: {self.question}\nAnswer: {self.answer}"


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved FAQ entry and its similarity score."""

    entry: FAQEntry
    score: float
