"""
CLI entry point.

Usage:
    python cli.py ingest [--docs-dir ./docs]
    python cli.py query "What did I write about Lake Formation permissions?" [OPTIONS]

Options (query):
    --show-sources          Print the top-k retrieved chunks and scores
    --filter-source TEXT    Only search within a specific file (e.g. aws_lake_formation.md)
    --filter-tag TEXT       Only search chunks tagged with this word (derived from filename)
    --top-k INTEGER         Number of chunks to retrieve (default: 5)
"""
import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()


@click.group()
def cli() -> None:
    """Personal Knowledge Base — RAG Q&A powered by OpenSearch + OpenAI."""


# ---------------------------------------------------------------------------
# ingest command
# ---------------------------------------------------------------------------

@cli.command()
@click.option(
    "--docs-dir",
    default="docs",
    show_default=True,
    help="Directory containing your documents (.pdf, .md, .txt).",
)
def ingest(docs_dir: str) -> None:
    """Load, chunk, embed, and index documents into OpenSearch."""
    from src.ingest import run_ingest
    run_ingest(docs_dir)


# ---------------------------------------------------------------------------
# query command
# ---------------------------------------------------------------------------

@cli.command()
@click.argument("question")
@click.option("--show-sources", is_flag=True, default=False, help="Print retrieved chunks.")
@click.option("--filter-source", default=None, help="Restrict to a specific source file.")
@click.option("--filter-tag", default=None, help="Restrict to chunks tagged with this word.")
@click.option("--top-k", default=5, show_default=True, help="Number of chunks to retrieve.")
def query(
    question: str,
    show_sources: bool,
    filter_source: str | None,
    filter_tag: str | None,
    top_k: int,
) -> None:
    """Ask a question and get an answer with citations."""
    from src.query import run_query

    with console.status("[bold green]Searching knowledge base…"):
        result = run_query(
            question,
            k=top_k,
            filter_source=filter_source,
            filter_tag=filter_tag,
        )

    # Answer panel
    console.print(
        Panel(result.answer, title="[bold cyan]Answer[/bold cyan]", border_style="cyan")
    )

    # Sources summary (always shown as a compact list)
    if result.sources:
        console.print("\n[bold]Sources:[/bold]")
        for i, src in enumerate(result.sources, 1):
            console.print(f"  [{i}] [green]{src.file}[/green]  score=[yellow]{src.score}[/yellow]")

    # Detailed chunks (opt-in)
    if show_sources and result.sources:
        console.print()
        table = Table(title="Retrieved Chunks", show_lines=True)
        table.add_column("#", style="dim", width=3)
        table.add_column("File", style="green")
        table.add_column("Score", style="yellow", width=8)
        table.add_column("Preview")

        for i, src in enumerate(result.sources, 1):
            table.add_row(str(i), src.file, str(src.score), src.preview)

        console.print(table)


if __name__ == "__main__":
    cli()
