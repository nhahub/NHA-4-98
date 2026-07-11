"""Entry point (local and Hugging Face Spaces).

Both modes serve the Gradio UI at '/', the REST API under '/api', and Swagger
UI on its own page at '/docs':

- Locally: a FastAPI app with Gradio mounted, run by uvicorn.
- On ZeroGPU Spaces (SPACE_ID set): Gradio must own the server via
  `demo.launch()`, so the API routes and docs pages are attached to Gradio's
  internal FastAPI app instead.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

try:
    # ZeroGPU Spaces refuse to start unless at least one @spaces.GPU function
    # exists. The LLM runs on Groq, so a tiny probe satisfies the check.
    import spaces

    @spaces.GPU(duration=10)
    def _zero_gpu_probe() -> str:
        return "ok"

except ImportError:
    pass

import gradio as gr
import uvicorn
from fastapi import FastAPI

from assistant import __version__
from assistant.api import router
from assistant.config import get_settings, setup_logging
from assistant.ui import build_ui

setup_logging()
logger = logging.getLogger("assistant.app")

_ON_SPACES = bool(os.getenv("SPACE_ID"))
_API_TITLE = "E-Commerce AI Assistant API"


def _attach_api(fastapi_app: FastAPI) -> None:
    """Attach the REST API and standalone docs pages to an existing app.

    The routes are built on a scratch app and inserted at the FRONT of the
    routing table, so Gradio's catch-all frontend route can never shadow
    them (Gradio also keeps adding routes asynchronously after launch).
    """
    scratch = FastAPI(
        title=_API_TITLE,
        description="Semantic product search and RAG chat over a product catalog.",
        version=__version__,
    )
    scratch.include_router(router, prefix="/api", tags=["assistant"])
    fastapi_app.router.routes[0:0] = list(scratch.router.routes)


def _run_on_spaces() -> None:
    """ZeroGPU-compatible startup: Gradio owns the server."""
    demo = build_ui()
    demo.launch(
        server_name=get_settings().host,
        server_port=get_settings().port,
        prevent_thread_lock=True,
        # SSR puts a Node server in front that swallows GET requests to
        # non-Gradio paths (/docs, /api/*); disable it so FastAPI serves them.
        ssr_mode=False,
    )
    _attach_api(demo.app)
    logger.info("API and Swagger docs attached to Gradio server.")
    demo.block_thread()


def _run_locally() -> None:
    """Local/self-hosted startup: FastAPI owns the server."""
    settings = get_settings()
    fastapi_app = FastAPI(
        title=_API_TITLE,
        description="Semantic product search and RAG chat over a product catalog.",
        version=__version__,
    )
    fastapi_app.include_router(router, prefix="/api", tags=["assistant"])
    fastapi_app = gr.mount_gradio_app(fastapi_app, build_ui(), path="/")
    logger.info("Starting server on %s:%d", settings.host, settings.port)
    uvicorn.run(fastapi_app, host=settings.host, port=settings.port)


if __name__ == "__main__":
    _run_on_spaces() if _ON_SPACES else _run_locally()
