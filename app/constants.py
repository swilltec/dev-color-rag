"""Application constants for the local RAG CLI."""

from __future__ import annotations

from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CORPUS_FILENAME = "devcolorfaq.txt"
DEFAULT_CORPUS_PATH = APP_ROOT / DEFAULT_CORPUS_FILENAME

DEFAULT_OLLAMA_HOST = "http://ollama:11434"
DEFAULT_OLLAMA_KEEP_ALIVE = -1
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

ENV_CORPUS_PATH = "CORPUS_PATH"
ENV_OLLAMA_HOST = "OLLAMA_HOST"
ENV_OLLAMA_MODEL = "OLLAMA_MODEL"
ENV_OLLAMA_KEEP_ALIVE = "OLLAMA_KEEP_ALIVE"
ENV_EMBEDDING_MODEL = "EMBEDDING_MODEL"

DEFAULT_TOP_K = 5
DEFAULT_REQUEST_TIMEOUT_SECONDS = 120
OLLAMA_TAGS_TIMEOUT_SECONDS = 10
EXIT_SUCCESS = 0
EXIT_FAILURE = 1
EXIT_KEYBOARD_INTERRUPT = 130

GENERATION_TEMPERATURE = 0.2
GENERATION_TOP_P = 0.9

LOG_FORMAT = "%(message)s"
LOG_LEVEL_NAME = "INFO"

EXIT_COMMANDS = frozenset({"exit", "quit"})
INSUFFICIENT_CONTEXT_MESSAGE = "The FAQ does not contain enough information to answer that."

BYTES_PER_UNIT = 1024
BYTE_UNITS = ("B", "KB", "MB", "GB", "TB")
FIRST_EMBEDDING_INDEX = 0
SORT_DESCENDING_STEP = -1
OLLAMA_PROGRESS_DEFAULT_BYTES = 0
LOCALHOST_OLLAMA_URL = "http://localhost:11434"

MODEL_PULL_STATUS = "Preparing local model"
MODEL_LOAD_STATUS = "Loading local model..."
INDEXING_STATUS = "Indexing FAQ entries..."
RETRIEVING_STATUS = "Finding the most relevant FAQ entries..."
THINKING_STATUS = "Composing a grounded answer..."
CHAT_GREETING = "Local /dev/color RAG. Type 'exit' or 'quit' to leave."
QUESTION_LABEL = "Question"
ANSWER_LABEL = "Assistant"
ASSISTANT_IDENTITY = (
    "I am a local /dev/color FAQ assistant. I answer questions by retrieving "
    "relevant FAQ entries and generating a grounded response from them."
)

ANSI_RESET = "\033[0m"
ANSI_BOLD = "\033[1m"
ANSI_DIM = "\033[2m"
ANSI_CYAN = "\033[36m"
ANSI_GREEN = "\033[32m"
CLEAR_LINE = "\r\033[K"

FAQ_ENTRY_PATTERN = r"(?ms)^\s*(\d+)\.\s+\*\*(.*?)\*\*\s*(.*?)(?=^\s*\d+\.\s+\*\*|\Z)"

IDENTITY_QUESTIONS = frozenset(
    {
        "who are you",
        "what are you",
        "what is this",
        "what is this assistant",
        "what is this chatbot",
        "what do you do",
    }
)
