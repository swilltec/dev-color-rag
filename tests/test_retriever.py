import unittest
from unittest.mock import patch

import numpy as np

from app.constants import FIRST_EMBEDDING_INDEX
from app.models import FAQEntry
from app.retriever import EmbeddingRetriever

FAQ_CAREER_ID = 1
FAQ_CITIES_ID = 2
FAKE_QUERY_BATCH_SIZE = 1
FAKE_VECTOR_MATCH = 1.0
FAKE_VECTOR_MISS = 0.0


class FakeSentenceTransformer:
    """Fake embedding model that records encode keyword arguments."""

    calls: list[dict[str, object]] = []

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def encode(self, texts: list[str], **kwargs: object) -> np.ndarray:
        self.calls.append(kwargs)
        if len(texts) == FAKE_QUERY_BATCH_SIZE:
            return np.array([[FAKE_VECTOR_MATCH, FAKE_VECTOR_MISS]])

        return np.array(
            [
                [FAKE_VECTOR_MATCH, FAKE_VECTOR_MISS],
                [FAKE_VECTOR_MISS, FAKE_VECTOR_MATCH],
            ]
        )


class TestEmbeddingRetriever(unittest.TestCase):
    def test_encode_disables_sentence_transformers_progress_bar(self) -> None:
        entries = [
            FAQEntry(FAQ_CAREER_ID, "Career?", "Mentorship and networking."),
            FAQEntry(FAQ_CITIES_ID, "Cities?", "San Francisco and New York."),
        ]
        FakeSentenceTransformer.calls = []

        with patch("app.retriever.SentenceTransformer", FakeSentenceTransformer):
            retriever = EmbeddingRetriever(entries, model_name="fake-model")
            results = retriever.search("career", top_k=FAKE_QUERY_BATCH_SIZE)

        self.assertEqual(
            results[FIRST_EMBEDDING_INDEX].entry.id,
            FAQ_CAREER_ID,
        )
        self.assertTrue(FakeSentenceTransformer.calls)
        for call in FakeSentenceTransformer.calls:
            self.assertIs(call["show_progress_bar"], False)
