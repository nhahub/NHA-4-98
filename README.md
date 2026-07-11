---
title: E-Commerce AI Assistant
emoji: 🛍️
colorFrom: indigo
colorTo: purple
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: mit
---

# 🛍️ E-Commerce AI Assistant

Production-grade semantic product search and RAG-powered shopping chat, built with **FastAPI**, **Gradio**, **FAISS**, and the **Groq API**. Deployable to Hugging Face Spaces with zero manual changes.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Overview

The assistant answers shopping questions and finds products using natural language:

- **Semantic product search** — FAISS cosine-similarity search over `BAAI/bge-small-en-v1.5` embeddings, with optional category filtering and top-K control.
- **AI chat assistant (RAG)** — every message retrieves the most relevant products, builds a grounded context, and generates an answer with a Groq-hosted LLM (`llama-3.3-70b-versatile` by default). Retrieved **sources are always returned**.
- **Context-aware conversation** — chat history is carried into the prompt (bounded by `MAX_HISTORY_TURNS`).
- **Fail-soft design** — without a `GROQ_API_KEY` (or if the API errors), the assistant degrades to retrieval-only answers instead of crashing.

## Architecture

```
User ──► Gradio UI ─┐
User ──► REST API ──┤
                    ▼
              Assistant (rag.py)
        query ─► Embedder (bge-small) ─► FAISS VectorStore ─► top-K products
                    │                                             │
                    └────────── context building ◄────────────────┘
                                     │
                             Groq LLM (llama-3.3-70b)
                                     │
                          answer + retrieved sources
```

Design decisions relative to the original research project this reimplements:

| Concern | Original | This implementation | Why |
|---|---|---|---|
| Orchestration | LangGraph 3-node linear graph | Plain Python pipeline | The flow is strictly linear; a graph framework added dependencies without value |
| Embeddings | `all-MiniLM-L6-v2` + custom dual encoder (`.pth` weights) | `BAAI/bge-small-en-v1.5` | Stronger retrieval quality (MTEB), no unreproducible custom weights |
| Generation | Groq rewriting a LoRA Flan-T5 answer (custom `.pth` weights) | Groq chat completion grounded in retrieved products | Same provider, one clean RAG call, no unreproducible fine-tuned weights |
| Serving | Two separate Flask apps, CUDA hardcoded | One FastAPI app + mounted Gradio, auto device | Single deployable unit, works on CPU |
| Indexing | One FAISS index per category on disk | One index + metadata filtering | Simpler, same behavior |

## Directory structure

```
.
├── app.py                  # Entry point (local + HF Spaces): FastAPI + mounted Gradio
├── data/
│   ├── products.json       # Product catalog (replace with your own)
│   └── index/              # Persisted FAISS index (auto-generated)
├── src/assistant/
│   ├── config.py           # .env-driven settings
│   ├── catalog.py          # Product model + catalog loading
│   ├── embeddings.py       # Lazy sentence-transformer embedder
│   ├── vector_store.py     # FAISS build/save/load/search with metadata
│   ├── llm.py              # Groq LLM client, fail-soft
│   ├── rag.py              # RAG pipeline (Assistant facade)
│   ├── api.py              # FastAPI routes + request/response models
│   └── ui.py               # Gradio interface
├── scripts/
│   └── deploy_hf.py        # One-command deploy to a Hugging Face Space
├── tests/                  # Smoke tests
├── requirements.txt
└── .env.example
```

## Installation

```bash
git clone <your-repo-url> && cd ecommerce-ai-assistant
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # optional — sensible defaults are built in
```

## Running locally

```bash
python app.py
```

Open http://localhost:7860 for the UI, http://localhost:7860/docs for the OpenAPI docs. On first use the embedding model (~130 MB) is downloaded and the FAISS index is built automatically. Set `GROQ_API_KEY` in `.env` to enable AI answers.

## Deploying to Hugging Face Spaces

1. Create a new Space with the **Gradio** SDK (ZeroGPU hardware is supported out of the box).
2. Push this repository to the Space (the YAML front-matter at the top of this README configures it).
3. Add `GROQ_API_KEY` as a **secret** in the Space settings (Settings → Variables and secrets).
4. Done — no other manual modifications required.

## API

All endpoints are prefixed with `/api`. Interactive docs at `/docs`.

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Status of index, embedder, and LLM |
| POST | `/api/chat` | RAG chat: `{"message": "...", "history": [{"role": "user", "content": "..."}]}` → answer + sources |
| POST | `/api/search` | Semantic search: `{"query": "...", "top_k": 5, "category": null}` → ranked products |
| POST | `/api/reindex` | Rebuild the FAISS index from `CATALOG_PATH` |

Example:

```bash
curl -s -X POST http://localhost:7860/api/search \
  -H "Content-Type: application/json" \
  -d '{"query": "wireless earbuds for running", "top_k": 3}'
```

## Environment variables

See [.env.example](.env.example). Highlights:

| Variable | Default | Purpose |
|---|---|---|
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers model for search |
| `GROQ_API_KEY` | *(empty)* | Groq API key — required for AI chat answers |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq chat model |
| `CATALOG_PATH` | `data/products.json` | Your product catalog (JSON list) |
| `TOP_K` | `5` | Retrieved products per query |
| `DEVICE` | `auto` | `auto` / `cpu` / `cuda` |

## Using your own catalog

Replace `data/products.json` with a JSON list of objects (`id`, `title`, `description`, `category`, `price`, `rating`, `url`), then call `POST /api/reindex` or restart.

## Screenshots

| Chat | Search |
|---|---|
| *(screenshot placeholder)* | *(screenshot placeholder)* |

## Future improvements

- Streaming token-by-token chat responses
- Hybrid retrieval (BM25 + dense) and cross-encoder reranking
- Multi-catalog / multi-tenant indexes
- Evaluation harness for retrieval and answer quality
- Streaming Groq responses and configurable multi-provider LLM backend

## License

MIT — see [LICENSE](LICENSE).
