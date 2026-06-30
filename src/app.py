"""Interactive CLI for the local RAG assistant.

    python -m src.app

Type a question (English or Arabic). Type 'exit' to quit.
"""
from __future__ import annotations

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

from .config import CONFIG
from .rag import RagAssistant

console = Console()


def main() -> None:
    console.print(
        Panel.fit(
            f"[bold]Local RAG Assistant[/bold]\n"
            f"chat: [cyan]{CONFIG.chat_model}[/cyan]  |  "
            f"embed: [cyan]{CONFIG.embed_model}[/cyan]  |  "
            f"store: {CONFIG.chroma_dir}/\n"
            f"Everything runs locally. Type 'exit' to quit.",
            border_style="green",
        )
    )
    try:
        assistant = RagAssistant()
    except Exception as exc:  # noqa: BLE001
        console.print(
            f"[red]Could not open the vector store ({exc}).[/red]\n"
            "Did you run:  [bold]python -m src.ingest data/sample_docs[/bold] ?"
        )
        return

    while True:
        try:
            question = console.input("\n[bold green]?[/bold green] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", ":q"}:
            break

        answer = assistant.ask(question)
        console.print(Markdown(answer.text))
        sources = answer.cited_sources()
        if sources:
            console.print("\n[dim]Sources:[/dim]")
            for s in sources:
                console.print(f"  [dim]{s}[/dim]")

    console.print("\n[dim]Goodbye.[/dim]")


if __name__ == "__main__":
    main()
