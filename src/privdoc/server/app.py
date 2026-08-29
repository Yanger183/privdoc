"""Gradio-powered local web UI.

Binds to ``127.0.0.1`` by default so the interface is only reachable from your
own machine. Pass ``--share`` only if you explicitly want a public share link.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import gradio as gr

logger = logging.getLogger(__name__)


def _build_ui(engine) -> gr.Blocks:
    import gradio as gr

    def answer(question: str, history: list) -> str:
        if not question or not question.strip():
            return "Please enter a question."
        result = engine.ask(question)

        lines = [result.answer]
        if result.sources:
            lines.append("\n**Sources:** " + ", ".join(f"`{s}`" for s in result.sources))
        return "\n".join(lines)

    with gr.Blocks(title="PrivDoc — local Q&A over your documents") as demo:
        gr.Markdown(
            "# PrivDoc\n"
            "Local-first, privacy-preserving Q&A over your own documents. "
            "Disconnected from the internet by default."
        )
        chatbot = gr.Chatbot(height=520)
        msg = gr.Textbox(
            placeholder="Ask anything about your documents…",
            show_label=False,
            container=False,
        )
        gr.ClearButton([msg, chatbot])

        def respond(message: str, history: list) -> tuple[str, list]:
            reply = answer(message, history or [])
            history = (history or []) + [(message, reply)]
            return "", history

        msg.submit(respond, [msg, chatbot], [msg, chatbot])
    return demo


def launch(config, host: str, port: int, share: bool) -> None:
    """Start the Gradio app (blocking)."""
    from ..engine import build_engine

    engine = build_engine(config)
    demo = _build_ui(engine)
    logger.info("Starting PrivDoc UI at http://%s:%s", host, port)
    demo.queue().launch(server_name=host, server_port=port, share=share)
