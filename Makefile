OLLAMA_MODEL ?= llama3.2:3b
OLLAMA_KEEP_ALIVE ?= -1
COMPOSE := OLLAMA_MODEL=$(OLLAMA_MODEL) OLLAMA_KEEP_ALIVE=$(OLLAMA_KEEP_ALIVE) docker compose

.DEFAULT_GOAL := start

.PHONY: help start clean

help:
	@echo "Local /dev/color RAG commands"
	@echo ""
	@echo "  make                               Start Ollama and interactive chat"
	@echo "  make start                         Start Ollama and interactive chat"
	@echo "  make clean                         Remove this stack's containers, volumes, and images"
	@echo ""
	@echo "Config:"
	@echo "  OLLAMA_MODEL=$(OLLAMA_MODEL)"
	@echo "  OLLAMA_KEEP_ALIVE=$(OLLAMA_KEEP_ALIVE)"

start:
	$(COMPOSE) run --rm -it app

clean:
	$(COMPOSE) down --rmi all --volumes --remove-orphans
