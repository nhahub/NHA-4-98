"""RAG pipeline: query -> retrieval -> context -> LLM -> answer with sources."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from .catalog import load_catalog
from .config import Settings
from .embeddings import Embedder
from .llm import LLM
from .vector_store import SearchHit, VectorStore

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = (
    "You are a friendly, knowledgeable e-commerce shopping assistant. "
    "Answer the customer's question using ONLY the product catalog excerpts "
    "provided below. Recommend specific products by name when relevant, "
    "mention prices and ratings, and be concise. If the catalog does not "
    "contain anything relevant, say so honestly and suggest the customer "
    "rephrase or browse other categories.\n\nProduct catalog excerpts:\n{context}"
)


@dataclass
class ChatResult:
    """Answer plus the retrieved products that grounded it."""

    answer: str
    sources: list[SearchHit] = field(default_factory=list)
    llm_used: bool = True


class Assistant:
    """Facade wiring together catalog, embeddings, vector store, and LLM."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._embedder = Embedder(settings.embedding_model, settings.device)
        self._store = VectorStore(self._embedder, settings.index_dir)
        self._llm = LLM(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
        )

    # -- lifecycle -----------------------------------------------------------

    def ensure_index(self) -> None:
        """Load the saved FAISS index, or build it from the catalog file."""
        if self._store.is_ready:
            return
        if self._store.load():
            return
        products = load_catalog(self._settings.catalog_path)
        self._store.build(products)

    def reindex(self) -> int:
        """Force a rebuild from the catalog file. Returns the product count."""
        products = load_catalog(self._settings.catalog_path)
        self._store.build(products)
        return self._store.size

    def status(self) -> dict:
        """System status for /health and the UI."""
        return {
            "index_ready": self._store.is_ready,
            "indexed_products": self._store.size,
            "categories": self._store.categories() if self._store.is_ready else [],
            "embedding_model": self._settings.embedding_model,
            "embedder_loaded": self._embedder.is_loaded,
            "llm_model": self._llm.model_name,
            "llm_provider": "groq",
            "llm_available": self._llm.is_available(),
        }

    # -- features ------------------------------------------------------------

    def search(
        self, query: str, top_k: int | None = None, category: str | None = None
    ) -> list[SearchHit]:
        """Semantic product search."""
        self.ensure_index()
        return self._store.search(query, top_k or self._settings.top_k, category)

    def chat(
        self, message: str, history: list[dict[str, str]] | None = None
    ) -> ChatResult:
        """Answer a customer message with RAG over the catalog.

        `history` is a list of {"role": "user"|"assistant", "content": ...} dicts.
        """
        self.ensure_index()
        hits = self._store.search(message, self._settings.top_k)
        context = "\n".join(h.product.context_text() for h in hits) or "(no matches)"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": _SYSTEM_PROMPT.format(context=context)}
        ]
        for turn in (history or [])[-2 * self._settings.max_history_turns:]:
            if turn.get("role") in ("user", "assistant") and turn.get("content"):
                messages.append({"role": turn["role"], "content": turn["content"]})
        messages.append({"role": "user", "content": message})

        answer = self._llm.generate(messages)
        if answer:
            return ChatResult(answer=answer, sources=hits, llm_used=True)
        return ChatResult(
            answer=self._fallback_answer(hits), sources=hits, llm_used=False
        )

    @staticmethod
    def _fallback_answer(hits: list[SearchHit]) -> str:
        """Retrieval-only response used when the LLM is unavailable."""
        if not hits:
            return (
                "I couldn't find matching products in the catalog. "
                "Try rephrasing your question."
            )
        lines = [
            "The AI assistant is offline (no GROQ_API_KEY configured), "
            "but here are the closest catalog matches:"
        ]
        for h in hits:
            p = h.product
            lines.append(f"- **{p.title}** (${p.price:.2f}, {p.rating}/5) — {p.description}")
        return "\n".join(lines)
