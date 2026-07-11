"""Product catalog: data model and loading."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class Product(BaseModel):
    """A single catalog item."""

    id: str
    title: str
    description: str = ""
    category: str = "general"
    price: float = Field(default=0.0, ge=0)
    rating: float = Field(default=0.0, ge=0, le=5)
    url: str = ""

    def search_text(self) -> str:
        """Text used for embedding: what a shopper's query should match."""
        return f"{self.title}. {self.category}. {self.description}"

    def context_text(self) -> str:
        """Compact representation injected into the LLM prompt."""
        return (
            f"- {self.title} | category: {self.category} | price: ${self.price:.2f} "
            f"| rating: {self.rating}/5 | {self.description}"
        )


def load_catalog(path: Path) -> list[Product]:
    """Load products from a JSON file (a list of product objects).

    Raises FileNotFoundError / ValueError with clear messages on bad input.
    """
    if not path.exists():
        raise FileNotFoundError(f"Catalog file not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Catalog file must contain a JSON list, got {type(raw).__name__}")
    products = [Product.model_validate(item) for item in raw]
    logger.info("Loaded %d products from %s", len(products), path)
    return products
