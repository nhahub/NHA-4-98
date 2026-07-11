"""FastAPI REST API for the e-commerce assistant."""

from __future__ import annotations

import logging
from functools import lru_cache

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .catalog import Product
from .config import get_settings
from .rag import Assistant

logger = logging.getLogger(__name__)

router = APIRouter()


@lru_cache(maxsize=1)
def get_assistant() -> Assistant:
    """Process-wide assistant singleton (models load lazily inside it)."""
    return Assistant(get_settings())


# -- Schemas -------------------------------------------------------------------


class ChatTurn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list)


class SourceOut(BaseModel):
    product: Product
    score: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceOut]
    llm_used: bool


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=50)
    category: str | None = None


class SearchResponse(BaseModel):
    query: str
    results: list[SourceOut]


class ReindexResponse(BaseModel):
    indexed_products: int


# -- Endpoints -----------------------------------------------------------------


@router.get("/health")
def health() -> dict:
    """Liveness plus model/index status."""
    return {"status": "ok", **get_assistant().status()}


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest) -> ChatResponse:
    """RAG chat: answer a customer message grounded in the product catalog."""
    try:
        result = get_assistant().chat(
            request.message, [t.model_dump() for t in request.history]
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Chat failed")
        raise HTTPException(status_code=500, detail="Internal error while answering; see server logs.") from exc
    return ChatResponse(
        answer=result.answer,
        sources=[SourceOut(product=h.product, score=h.score) for h in result.sources],
        llm_used=result.llm_used,
    )


@router.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    """Semantic product search over the FAISS index."""
    try:
        hits = get_assistant().search(request.query, request.top_k, request.category)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Search failed")
        raise HTTPException(status_code=500, detail="Internal error while searching; see server logs.") from exc
    return SearchResponse(
        query=request.query,
        results=[SourceOut(product=h.product, score=h.score) for h in hits],
    )


@router.post("/reindex", response_model=ReindexResponse)
def reindex() -> ReindexResponse:
    """Rebuild the FAISS index from the catalog file on disk."""
    try:
        count = get_assistant().reindex()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Reindex failed")
        raise HTTPException(status_code=500, detail="Internal error while reindexing; see server logs.") from exc
    return ReindexResponse(indexed_products=count)
