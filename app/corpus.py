"""Load and parse the /dev/color FAQ corpus file."""

from __future__ import annotations

import re
from pathlib import Path

from app.constants import DEFAULT_CORPUS_PATH, FAQ_ENTRY_PATTERN
from app.models import FAQEntry


def load_faq_entries(corpus_path: str | Path | None = None) -> list[FAQEntry]:
    """Read and parse FAQ entries from a numbered Markdown-style corpus file."""
    path = Path(corpus_path or DEFAULT_CORPUS_PATH)
    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    corpus = path.read_text(encoding="utf-8")
    # Entries use the assignment's numbered Markdown format:
    # 1. **Question?**
    #    Answer text...
    pattern = re.compile(FAQ_ENTRY_PATTERN)
    entries: list[FAQEntry] = []

    for match in pattern.finditer(corpus):
        entries.append(
            FAQEntry(
                id=int(match.group(1)),
                question=_normalize_whitespace(match.group(2)),
                answer=_normalize_whitespace(match.group(3)),
            )
        )

    if not entries:
        raise ValueError("No FAQ entries were parsed from the corpus file.")

    return entries


def _normalize_whitespace(value: str) -> str:
    """Collapse repeated whitespace to make corpus text stable for retrieval."""
    return re.sub(r"\s+", " ", value).strip()
