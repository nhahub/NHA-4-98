"""FAISS vector store: build, save, load, and search with metadata."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

from .catalog import Product
from .embeddings import Embedder

logger = logging.getLogger(__name__)

_INDEX_FILE = "products.faiss"
_META_FILE = "products.json"


@dataclass(frozen=True)
class SearchHit:
    """A single retrieval result."""

    product: Product
    score: float  # cosine similarity in [-1, 1]


class VectorStore:
    """Cosine-similarity FAISS index over the product catalog.

    Vectors are L2-normalized, so inner product == cosine similarity.
    """

    def __init__(self, embedder: Embedder, index_dir: Path) -> None:
        self._embedder = embedder
        self._index_dir = index_dir
        self._index: faiss.Index | None = None
        self._products: list[Product] = []

    @property
    def is_ready(self) -> bool:
        return self._index is not None and len(self._products) > 0

    @property
    def size(self) -> int:
        return len(self._products)

    def build(self, products: list[Product]) -> None:
        """(Re)build the index from a product list and persist it."""
        if not products:
            raise ValueError("Cannot build an index from an empty catalog.")
        logger.info("Building FAISS index for %d products...", len(products))
        vectors = self._embedder.encode([p.search_text() for p in products])
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        self._index = index
        self._products = products
        self.save()
        logger.info("Index built (%d vectors, dim=%d).", index.ntotal, vectors.shape[1])

    def save(self) -> None:
        """Persist index and product metadata to disk."""
        if self._index is None:
            raise RuntimeError("No index to save.")
        self._index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(self._index_dir / _INDEX_FILE))
        meta = [p.model_dump() for p in self._products]
        (self._index_dir / _META_FILE).write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )

    def load(self) -> bool:
        """Load a previously saved index. Returns True on success."""
        index_path = self._index_dir / _INDEX_FILE
        meta_path = self._index_dir / _META_FILE
        if not index_path.exists() or not meta_path.exists():
            return False
        try:
            index = faiss.read_index(str(index_path))
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            products = [Product.model_validate(m) for m in meta]
            if index.ntotal != len(products):
                logger.warning("Index/metadata size mismatch; ignoring saved index.")
                return False
            self._index = index
            self._products = products
            logger.info("Loaded saved index with %d products.", len(products))
            return True
        except Exception:
            logger.exception("Failed to load saved index; it will be rebuilt.")
            return False

    def search(
        self, query: str, top_k: int = 5, category: str | None = None
    ) -> list[SearchHit]:
        """Return the top_k most similar products, optionally filtered by category."""
        if not self.is_ready:
            raise RuntimeError("Vector index is not built yet.")
        query_vec = self._embedder.encode([query])
        # Over-fetch when filtering so the filter doesn't starve results.
        fetch_k = min(self.size, top_k * 5 if category else top_k)
        scores, indices = self._index.search(query_vec, fetch_k)

        hits: list[SearchHit] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            product = self._products[int(idx)]
            if category and product.category.lower() != category.lower():
                continue
            hits.append(SearchHit(product=product, score=float(score)))
            if len(hits) >= top_k:
                break
        return hits

    def categories(self) -> list[str]:
        """Distinct categories present in the indexed catalog."""
        return sorted({p.category for p in self._products})
