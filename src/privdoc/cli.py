"""Command-line interface for PrivDoc."""

from __future__ import annotations

import logging
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .config import Config
from .engine import build_engine

app = typer.Typer(
    name="privdoc",
    help=(
        "Local-first Q&A over your own documents (RAG). Data stays on your "
        "machine by default."
    ),
    no_args_is_help=True,
    add_completion=False,
)

console = Console()


# ------------------------------------------------------------- entry helper --
def _load_config() -> Config:
    log_level = "DEBUG" if logging.getLevelName(logging.getLogger().level) == "DEBUG" else "INFO"
    logging.basicConfig(
        level=getattr(logging, log_level),
        format="%(levelname)s %(name)s: %(message)s",
    )
    return Config()


@app.command("index")
def index(
    doc_dir: Path = typer.Option(
        None,
        "--doc-dir",
        "-d",
        exists=False,
        help="Directory of documents to index (defaults to config).",
    ),
    index_dir: Path = typer.Option(
        None,
        "--index-dir",
        "-i",
        exists=False,
        help="Where to persist the vector index (defaults to config).",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Rebuild the index from scratch, ignoring cache.",
    ),
) -> None:
    """Index documents and build the searchable vector store."""
    cfg = Config.from_cli(str(doc_dir) if doc_dir else None, str(index_dir) if index_dir else None)
    cfg.force_reindex = force
    engine = build_engine(cfg)
    n = engine.index()

    if n:
        console.print(Panel(f"✓ Indexed {n} chunks into {cfg.index_dir}", style="green"))
    else:
        console.print(
            Panel("No new content to index — corpus is already up to date.", style="yellow")
        )


@app.command("ask")
def ask(
    question: str = typer.Argument(..., help="The question to ask over your documents."),
    doc_dir: Path = typer.Option(
        None, "--doc-dir", "-d", exists=False, help="Docs directory override."
    ),
    index_dir: Path = typer.Option(
        None, "--index-dir", "-i", exists=False, help="Index directory override."
    ),
    top_k: int = typer.Option(5, "--top-k", help="Number of chunks to retrieve."),
    show_evidence: bool = typer.Option(
        False,
        "--show-evidence",
        help="Print the retrieved chunks used to build the answer.",
    ),
) -> None:
    """Ask a question and get a grounded, cited answer."""
    cfg = Config.from_cli(str(doc_dir) if doc_dir else None, str(index_dir) if index_dir else None)
    cfg.top_k = top_k
    engine = build_engine(cfg)
    result = engine.ask(question)

    console.print(Panel(Text(result.answer), title="Answer", border_style="cyan"))
    if result.sources:
        console.print("Sources:", style="bold")
        for src in result.sources:
            console.print(f"  • {src}")
    if show_evidence and result.evidence:
        table = Table(title="Retrieved evidence", show_lines=True)
        table.add_column("#", style="bold")
        table.add_column("Source")
        table.add_column("Score")
        table.add_column("Snippet")
        for i, ev in enumerate(result.evidence, start=1):
            snippet = ev.text[:220] + ("…" if len(ev.text) > 220 else "")
            table.add_row(str(i), ev.source, f"{ev.score:.3f}", snippet)
        console.print(table)


@app.command("serve")
def serve(
    host: str = typer.Option(
        "127.0.0.1", "--host", help="Interface to bind (default: loopback only)."
    ),
    port: int = typer.Option(7860, "--port", help="Port for the web UI."),
    share: bool = typer.Option(False, "--share", help="Create a temporary public share link."),
) -> None:
    """Launch the local Gradio web UI."""
    try:
        from .server.app import launch
    except ImportError as exc:  # pragma: no cover
        console.print(
            "[red]Web UI dependencies missing. "
            "Install with: pip install 'privdoc[ui]'[/red]\n"
            f"{exc}"
        )
        raise typer.Exit(code=1) from None
    launch(config=Config(), host=host, port=port, share=share)


@app.command("status")
def status(
    index_dir: Path | None = typer.Option(None, "--index-dir", "-i", exists=False),
) -> None:
    """Show whether a model server is reachable and how big the index is."""
    cfg = Config.from_cli(None, str(index_dir) if index_dir else None)
    engine = build_engine(cfg)

    table = Table(title="PrivDoc status")
    table.add_column("Item", style="bold")
    table.add_column("Value")

    try:
        count = engine._store.count()
        table.add_row("Indexed chunks", str(count))
    except Exception:
        table.add_row("Indexed chunks", "unavailable")

    from .engine import enum_local_ollama_models

    models = enum_local_ollama_models(cfg.ollama)
    if models:
        table.add_row("Ollama", f"online ({', '.join(models[:3])}…)")
    else:
        table.add_row("Ollama", "offline (start `ollama serve` on localhost:11434)")

    console.print(table)


if __name__ == "__main__":
    app()
