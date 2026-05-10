"""Semantic retrieval over parsed FAQ entries."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from app.constants import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_TOP_K,
    FIRST_EMBEDDING_INDEX,
    SORT_DESCENDING_STEP,
)
from app.models import FAQEntry, RetrievalResult

try:
    from sentence_transformers import SentenceTransformer
except ModuleNotFoundError:
    SentenceTransformer = None


def _corpus_hash(entries: list[FAQEntry], model_name: str) -> str:
    h = hashlib.sha256(model_name.encode())
    for entry in entries:
        h.update(entry.text.encode())
    return h.hexdigest()


class EmbeddingRetriever:
    """Embed FAQ entries and return the most similar entries for a query."""

    def __init__(
        self,
        entries: list[FAQEntry],
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        cache_path: Path | None = None,
    ) -> None:
        if not entries:
            raise ValueError("At least one FAQ entry is required.")
        if SentenceTransformer is None:
            raise ModuleNotFoundError(
                "sentence-transformers is required. Install dependencies with "
                "`pip install -r requirements.txt` or run the Docker image."
            )

        self.entries = entries
        self.model = SentenceTransformer(model_name)

        key = _corpus_hash(entries, model_name)
        if cache_path and cache_path.exists():
            cached = np.load(cache_path, allow_pickle=False)
            if str(cached["key"]) == key:
                self.embeddings = cached["embeddings"]
                return

        self.embeddings = self.model.encode(
            [entry.text for entry in entries],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        if cache_path:
            np.savez(cache_path, embeddings=self.embeddings, key=np.array(key))

    def search(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[RetrievalResult]:
        """Return the top matching FAQ entries for a user query."""
        query = query.strip()
        if not query:
            return []

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )[FIRST_EMBEDDING_INDEX]
        # Embeddings are normalized, so dot product is cosine similarity.
        scores = np.dot(self.embeddings, query_embedding)
        top_indices = np.argsort(scores)[::SORT_DESCENDING_STEP][:top_k]

        return [
            RetrievalResult(entry=self.entries[index], score=float(scores[index]))
            for index in top_indices
        ]
