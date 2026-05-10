"""Terminal presentation helpers for the interactive CLI."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from typing import TextIO

from app.constants import (
    ANSI_BOLD,
    ANSI_CYAN,
    ANSI_DIM,
    ANSI_GREEN,
    ANSI_RESET,
    ANSWER_LABEL,
    CHAT_GREETING,
    CLEAR_LINE,
    MODEL_PULL_STATUS,
    QUESTION_LABEL,
)
from app.constants import BYTE_UNITS, BYTES_PER_UNIT


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in BYTE_UNITS:
        if value < BYTES_PER_UNIT or unit == BYTE_UNITS[-1]:
            return f"{value:.1f} {unit}"
        value /= BYTES_PER_UNIT
    return f"{value:.1f} {BYTE_UNITS[-1]}"


def style(text: str, *codes: str) -> str:
    """Wrap text in ANSI style codes for terminal display."""
    return f"{''.join(codes)}{text}{ANSI_RESET}"


def question_prompt() -> str:
    """Return the styled prompt used for interactive questions."""
    return f"\n{style(QUESTION_LABEL, ANSI_BOLD, ANSI_CYAN)}: "


def print_greeting() -> None:
    """Print the styled interactive-chat greeting."""
    print(style(CHAT_GREETING, ANSI_BOLD))


def print_answer(tokens: Iterator[str]) -> None:
    """Stream answer tokens to stdout with a styled label."""
    sys.stdout.write(f"\n{style(ANSWER_LABEL, ANSI_BOLD, ANSI_GREEN)}: Thinking...")
    sys.stdout.flush()
    for token in tokens:
        sys.stdout.write(token)
        sys.stdout.flush()
    sys.stdout.write("\n")


class StatusLine:
    """Show short status text that can be cleared before the final answer."""

    def __init__(self, stream: TextIO = sys.stderr) -> None:
        self.stream = stream
        self.visible = False

    def show(self, message: str) -> None:
        """Display a transient status message on one terminal line."""
        self.stream.write(f"{CLEAR_LINE}{style(message, ANSI_DIM)}")
        self.stream.flush()
        self.visible = True

    def clear(self) -> None:
        """Remove the transient status line if one is currently visible."""
        if self.visible:
            self.stream.write(CLEAR_LINE)
            self.stream.flush()
            self.visible = False


def clear_on_first_token(tokens: Iterator[str], status: StatusLine) -> Iterator[str]:
    """Clear transient status output as soon as the streamed answer starts."""
    cleared = False
    for token in tokens:
        # Keep "Composing..." visible while Ollama is thinking. Once the first
        # token arrives, clear that status before printing the answer label.
        if not cleared:
            status.clear()
            cleared = True
        yield token

    # If Ollama returns no tokens, still clear the status line so the terminal
    # does not get stuck showing stale progress text.
    if not cleared:
        status.clear()


class PullProgress:
    """Report Ollama model download progress."""

    def __init__(self, model: str, stream: TextIO = sys.stderr) -> None:
        self.model = model
        self.stream = stream
        self.visible = False

    def __call__(self, completed: int, total: int) -> None:
        self.stream.write(
            f"{CLEAR_LINE}"
            f"{MODEL_PULL_STATUS}: {self.model} "
            f"({format_bytes(completed)} of {format_bytes(total)})"
        )
        self.stream.flush()
        self.visible = True

    def finish(self) -> None:
        """End the single-line progress display before normal logging resumes."""
        if self.visible:
            self.stream.write("\n")
            self.stream.flush()
            self.visible = False
