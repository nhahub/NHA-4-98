"""Gradio interface: chat with sources, semantic search, and system status."""

from __future__ import annotations

import logging

import gradio as gr

from .api import get_assistant

logger = logging.getLogger(__name__)

_CSS = """
.gradio-container { max-width: 1400px !important; margin: auto; padding: 0 16px; }
#app-header { text-align: center; margin: 4px 0 0 0; }
#sources-box {
    max-height: 560px; overflow-y: auto;
    border: 1px solid var(--border-color-primary);
    border-radius: var(--block-radius); padding: 12px;
}
footer { display: none !important; }
@media (max-width: 768px) {
    .gradio-container { padding: 0 6px; }
    #sources-box { max-height: 300px; }
}
"""


def _format_sources(hits) -> str:
    if not hits:
        return "*No sources retrieved.*"
    lines = ["### Retrieved products"]
    for h in hits:
        p = h.product
        link = f" — [link]({p.url})" if p.url else ""
        lines.append(
            f"**{p.title}** · `{p.category}` · ${p.price:.2f} · ⭐ {p.rating}/5 "
            f"· similarity {h.score:.3f}{link}\n\n{p.description}\n"
        )
    return "\n".join(lines)


_MAX_MESSAGE_CHARS = 2000  # keep in sync with the API's ChatRequest limit


def _chat_fn(message: str, history: list[dict]):
    message = (message or "").strip()[:_MAX_MESSAGE_CHARS]
    if not message:
        return history, "", "*No sources retrieved.*"
    try:
        clean_history = [
            {"role": t["role"], "content": t["content"]}
            for t in history
            if t.get("role") in ("user", "assistant") and isinstance(t.get("content"), str)
        ]
        result = get_assistant().chat(message, clean_history)
        answer, sources = result.answer, _format_sources(result.sources)
        if not result.llm_used:
            logger.warning("LLM unavailable; served retrieval-only answer.")
    except Exception as exc:
        logger.exception("Chat failed in UI")
        answer, sources = f"Sorry, something went wrong: {exc}", "*No sources retrieved.*"
    history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]
    return history, "", sources


def _search_fn(query: str, top_k: int, category: str):
    query = (query or "").strip()
    if not query:
        return []
    try:
        cat = None if category in ("", "All") else category
        hits = get_assistant().search(query, int(top_k), cat)
        return [
            [h.product.title, h.product.category, f"${h.product.price:.2f}",
             f"{h.product.rating}/5", f"{h.score:.3f}", h.product.description]
            for h in hits
        ]
    except Exception as exc:
        logger.exception("Search failed in UI")
        return [["Error", "", "", "", "", str(exc)]]


def _status_fn() -> str:
    try:
        s = get_assistant().status()
        return (
            f"**Index**: {'ready' if s['index_ready'] else 'not built'} "
            f"({s['indexed_products']} products, {len(s['categories'])} categories)\n\n"
            f"**Embedding model**: `{s['embedding_model']}` "
            f"({'loaded' if s['embedder_loaded'] else 'lazy — loads on first query'})\n\n"
            f"**LLM**: `{s['llm_model']}` via Groq "
            f"({'available' if s['llm_available'] else 'UNAVAILABLE — set GROQ_API_KEY; retrieval-only fallback active'})"
        )
    except Exception as exc:
        return f"Status unavailable: {exc}"


def _category_choices() -> list[str]:
    try:
        assistant = get_assistant()
        assistant.ensure_index()
        return ["All"] + assistant.status()["categories"]
    except Exception:
        logger.exception("Could not load categories")
        return ["All"]


def build_ui() -> gr.Blocks:
    """Assemble the Gradio Blocks app (mounted onto FastAPI)."""
    with gr.Blocks(
        title="E-Commerce AI Assistant",
        theme=gr.themes.Soft(primary_hue="indigo", neutral_hue="slate"),
        css=_CSS,
    ) as demo:
        gr.Markdown(
            "# 🛍️ E-Commerce AI Assistant\n"
            "Your intelligent shopping companion — ask in natural language, "
            "discover the right products instantly, and get answers grounded "
            "in real catalog data.\n\n"
            "<small>Developers: explore the REST API via "
            "[Swagger UI](/docs) · [ReDoc](/redoc)</small>",
            elem_id="app-header",
        )

        with gr.Tab("💬 Chat"):
            chatbot = gr.Chatbot(
                label="Assistant",
                height="55vh",
                type="messages",
                show_copy_button=True,
            )
            with gr.Row():
                msg = gr.Textbox(
                    show_label=False,
                    placeholder="e.g. I need wireless earbuds for running under $100",
                    scale=5,
                    container=False,
                )
                send = gr.Button("Send", variant="primary", scale=1, min_width=90)
            clear = gr.Button("🗑️ Clear conversation", size="sm")
            with gr.Accordion("📚 Retrieved sources", open=False):
                sources_md = gr.Markdown("*No sources retrieved.*", elem_id="sources-box")
            send.click(_chat_fn, [msg, chatbot], [chatbot, msg, sources_md])
            msg.submit(_chat_fn, [msg, chatbot], [chatbot, msg, sources_md])
            clear.click(
                lambda: ([], "", "*No sources retrieved.*"),
                None,
                [chatbot, msg, sources_md],
            )

        with gr.Tab("🔍 Search"):
            with gr.Row():
                query = gr.Textbox(label="Search query", placeholder="e.g. noise cancelling headphones", scale=3)
                top_k = gr.Slider(1, 20, value=5, step=1, label="Results", scale=1)
                category = gr.Dropdown(choices=_category_choices(), value="All", label="Category", scale=1)
            search_btn = gr.Button("Search", variant="primary")
            results = gr.Dataframe(
                headers=["Title", "Category", "Price", "Rating", "Similarity", "Description"],
                interactive=False,
                wrap=True,
            )
            search_btn.click(_search_fn, [query, top_k, category], results)
            query.submit(_search_fn, [query, top_k, category], results)

        with gr.Tab("⚙️ Status"):
            status_md = gr.Markdown(_status_fn())
            refresh = gr.Button("Refresh")
            refresh.click(_status_fn, None, status_md)

    return demo
