# Local /dev/color RAG

A fully local RAG chatbot for the `/dev/color` FAQ. It reads the corpus from `devcolorfaq.txt`, retrieves the most relevant entries using local sentence embeddings, and asks a local Ollama model to answer using only that retrieved context.

The goal is not to build a huge framework — keep the system understandable, runnable on a normal laptop without external API calls, and easy to inspect when an answer looks wrong.

## How It Works

```text
question -> EmbeddingRetriever.search() -> top FAQ entries -> build_prompt() -> Ollama -> streamed answer
```

The corpus is parsed into numbered question-and-answer entries, each embedded with `sentence-transformers/all-MiniLM-L6-v2` and cached locally in `devcolorfaq.embeddings.npz`. At query time, the top-k entries by cosine similarity are retrieved and sent as context to Ollama, which streams the answer back.

The corpus parser (`app/corpus.py`) expects this numbered Markdown format:

```text
1. **Question?**
   Answer text...
```

## Codebase

Built on Python 3.12, `sentence-transformers`, `numpy`, `requests`, and Ollama. Docker Compose is the recommended way to run everything together.

```text
app/
  cli.py        CLI entry point and chat loop
  config.py     runtime configuration from defaults and environment variables
  constants.py  shared defaults, messages, ANSI styles, and parser settings
  corpus.py     FAQ file parsing and whitespace normalization
  llm.py        Ollama HTTP client and grounded prompt construction
  models.py     shared dataclasses
  retriever.py  sentence-transformer retrieval and embedding cache
  ui.py         terminal formatting, status lines, and pull progress

tests/
  test_cli.py
  test_corpus.py
  test_llm.py
  test_retriever.py
  test_ui.py
```

I used `llama3.2:3b` by default because it gives better grounded answers than the 1B model while still being realistic for a local CPU-first setup.

## Quickstart (Docker)

From this directory:

```bash
make
```

That starts the Docker Compose stack, waits for Ollama, pulls the model if missing, builds or loads the FAQ embeddings, and opens the chat prompt.

> **First run:** Docker needs to build the image, Ollama may need to pull the model (~2 GB), and sentence-transformers may download the embedding model. Budget several minutes for the first startup. After that, Docker volumes cache everything and startup is much faster.

To use a different model:

```bash
make OLLAMA_MODEL=mistral:7b
```

If `make` is not available, run the app with Docker Compose directly:

```bash
OLLAMA_MODEL=llama3.2:3b docker compose run --rm -it app
```

To clean up the Docker stack:

```bash
OLLAMA_MODEL=llama3.2:3b docker compose down --rmi all --volumes --remove-orphans
```

## Run Without Docker

Use Python 3.11 or 3.12. Python 3.14 may be too new for parts of the ML dependency stack.

Install and start Ollama on the host, then:

```bash
ollama pull llama3.2:3b
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set these once to avoid repeating them in every command:

```bash
export OLLAMA_MODEL=llama3.2:3b
export OLLAMA_URL=http://localhost:11434
```

Then start the chat:

```bash
python -m app.cli --ollama-url $OLLAMA_URL
```

## CLI Options

Ask one question and exit:

```bash
python -m app.cli "How can /dev/color help me develop my career?" --ollama-url $OLLAMA_URL
```

Change the number of retrieved FAQ entries:

```bash
python -m app.cli --top-k 3 --ollama-url $OLLAMA_URL
```

Use a different corpus file:

```bash
python -m app.cli --corpus-path path/to/faq.txt --ollama-url $OLLAMA_URL
```

Control how long Ollama keeps the model loaded. The default `--keep-alive -1` keeps it loaded until Ollama stops. To expire after 30 minutes instead:

```bash
python -m app.cli --keep-alive 30m --ollama-url $OLLAMA_URL
```

## Configuration

The main defaults live in `app/constants.py`. These environment variables override the runtime configuration:

| Variable | Purpose | Default |
| --- | --- | --- |
| `CORPUS_PATH` | FAQ corpus path | `devcolorfaq.txt` |
| `EMBEDDING_MODEL` | sentence-transformers model | `sentence-transformers/all-MiniLM-L6-v2` |
| `OLLAMA_HOST` | Ollama base URL | `http://ollama:11434` in Docker |
| `OLLAMA_MODEL` | Ollama generation model | Set by `make`; required for direct Python runs unless `--model` is passed |
| `OLLAMA_KEEP_ALIVE` | How long Ollama keeps the model loaded after startup and each response | `-1` |

## Tests

The unit tests run offline. They mock the expensive or external parts so they do not call Ollama or download embedding models.

```bash
python -m pytest
```

## Sample Questions

After starting the chat with `make`, these are good smoke-test questions:

- `How can /dev/color help me develop my career?`
- `How can I contribute to /dev/color?`
- `In which cities were /dev/color events hosted?`


## Design Tradeoffs

- The first Docker startup can take several minutes because it builds the image and downloads local model assets.
- Answers stream in roughly 40 seconds on CPU — not fast, but it works. In production I would swap in OpenAI embeddings and a hosted model and get that down considerably. The project is batteries included by design.
- **Local-only.** Better privacy, no API keys needed, but local models are slower and less capable than hosted frontier models.
- **Small embedding model.** `all-MiniLM-L6-v2` is fast and lightweight and works well for a small FAQ, but it can miss nuance compared with larger models.
- **No vector database.** For this corpus, a local `.npz` file and `numpy` similarity search is completely sufficient. A vector database would add operational weight without much benefit at this scale.
- **No chunking.** The FAQ entries are small enough that treating each as an atomic retrieval unit is fine. For longer documents I would add a chunking step before embedding.
- **Top-k without reranking.** Keeps retrieval easy to understand. If the top embedding matches are weak, the final answer will be too.
- **Grounded prompting, not guaranteed.** Prompting the model to stay inside the FAQ context reduces hallucination risk, but does not mathematically prevent it.
- **Simple Markdown parser.** Practical for this corpus and easy to test, but not a general document ingestion pipeline.

## Future Improvements

- Add answer citations so the final response points back to specific FAQ link online.
- Add a retrieval evaluation set for the required questions and other common FAQ queries.
- Add reranking after embedding search to improve context quality.
- Support chunking for longer documents instead of treating each FAQ entry as one retrieval unit.
- Add a confidence threshold so the app refuses more aggressively when retrieval scores are low.
- Add a lightweight web UI or API wrapper for use outside a terminal.
- Document expected memory, speed, and quality tradeoffs for a few Ollama model options.

## Current Limits

This app only knows what is in the FAQ corpus. It should not be treated as a general `/dev/color` knowledge base and should not answer from outside knowledge. When the FAQ does not contain enough information, the intended behavior is to say so directly.
