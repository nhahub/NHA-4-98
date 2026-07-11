"""Smoke tests: catalog loading, vector store round-trip, and API wiring.

These use a tiny fake embedder so no models are downloaded.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from assistant.catalog import Product, load_catalog
from assistant.vector_store import VectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class FakeEmbedder:
    """Deterministic hash-based embedder for tests."""

    is_loaded = True

    def encode(self, texts: list[str]) -> np.ndarray:
        rng_vectors = []
        for text in texts:
            rng = np.random.default_rng(abs(hash(text)) % (2**32))
            v = rng.normal(size=32).astype("float32")
            rng_vectors.append(v / np.linalg.norm(v))
        return np.stack(rng_vectors)


def test_load_catalog():
    products = load_catalog(PROJECT_ROOT / "data" / "products.json")
    assert len(products) >= 20
    assert all(isinstance(p, Product) for p in products)
    assert all(p.title and p.id for p in products)


def test_vector_store_roundtrip(tmp_path):
    products = load_catalog(PROJECT_ROOT / "data" / "products.json")[:10]
    store = VectorStore(FakeEmbedder(), tmp_path)
    store.build(products)
    assert store.is_ready and store.size == 10

    # Exact search text should return itself first (identical vector).
    hits = store.search(products[0].search_text(), top_k=3)
    assert hits and hits[0].product.id == products[0].id

    # Reload from disk.
    store2 = VectorStore(FakeEmbedder(), tmp_path)
    assert store2.load() and store2.size == 10


def test_category_filter(tmp_path):
    products = load_catalog(PROJECT_ROOT / "data" / "products.json")
    store = VectorStore(FakeEmbedder(), tmp_path)
    store.build(products)
    hits = store.search("anything", top_k=5, category="sports")
    assert all(h.product.category == "sports" for h in hits)
