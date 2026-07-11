"""Sentence embedding service with lazy, cached model loading."""

from __future__ import annotations

import logging
import os

import numpy as np

logger = logging.getLogger(__name__)

def _resolve_device(device: str) -> str | None:
    """Map the DEVICE setting to a sentence-transformers device.

    On ZeroGPU Spaces the main process reports a fake CUDA device that yields
    garbage outputs, so 'auto' must resolve to CPU there.
    """
    if device != "auto":
        return device
    if os.getenv("SPACE_ID") or os.getenv("SPACES_ZERO_GPU"):
        return "cpu"
    return None  # let sentence-transformers pick


class Embedder:
    """Wraps a SentenceTransformer model; loads it on first use."""

    def __init__(self, model_name: str, device: str = "auto") -> None:
        self._model_name = model_name
        self._device = _resolve_device(device)
        self._model = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model '%s'...", self._model_name)
            self._model = SentenceTransformer(self._model_name, device=self._device)
            logger.info("Embedding model ready.")
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts to L2-normalized float32 vectors (N, dim)."""
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=64,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")
