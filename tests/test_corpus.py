import tempfile
import unittest
from pathlib import Path

from app.corpus import load_faq_entries
from app.models import FAQEntry


class TestCorpus(unittest.TestCase):
    def test_load_faq_entries_parses_numbered_markdown(self) -> None:
        """FAQ files are parsed into normalized question-and-answer entries."""
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "faq.txt"
            corpus.write_text(
                """
                1. **What is /dev/color?**
                   A community for Black technologists.

                2. **How do I contribute?**
                   Donate, mentor, or sponsor events.
                """,
                encoding="utf-8",
            )

            entries = load_faq_entries(corpus)

        self.assertEqual(
            entries,
            [
                FAQEntry(1, "What is /dev/color?", "A community for Black technologists."),
                FAQEntry(2, "How do I contribute?", "Donate, mentor, or sponsor events."),
            ],
        )

    def test_load_faq_entries_normalizes_whitespace(self) -> None:
        """Line wrapping and indentation should not leak into retrieved context."""
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "faq.txt"
            corpus.write_text(
                "1. **What   is it?**\n"
                "   This answer spans\n"
                "   multiple     spaces.\n",
                encoding="utf-8",
            )

            [entry] = load_faq_entries(corpus)

        self.assertEqual(entry.question, "What is it?")
        self.assertEqual(entry.answer, "This answer spans multiple spaces.")

    def test_load_faq_entries_raises_for_missing_file(self) -> None:
        """A missing corpus should fail clearly during startup."""
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_faq_entries(Path(directory) / "missing.txt")

    def test_load_faq_entries_raises_for_unparseable_file(self) -> None:
        """Unparseable corpus content should not silently produce an empty app."""
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "faq.txt"
            corpus.write_text("No numbered Markdown FAQ entries here.", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "No FAQ entries"):
                load_faq_entries(corpus)
