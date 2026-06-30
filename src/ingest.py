"""Index a folder of documents into a local ChromaDB collection.

Usage:
    python -m src.ingest data/sample_docs
    python -m src.ingest /path/to/your/manuals
"""
from __future__ import annotations

import sys
from pathlib import Path

import chromadb
import ollama
from rich.console import Console
from rich.progress import track

from .chunking import Chunk, chunk_document
from .config import CONFIG

console = Console()

SUPPORTED = {".pdf", ".md", ".txt"}


def _read_pdf(path: Path) -> list[str]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    return [(page.extract_text() or "") for page in reader.pages]


def _read_text(path: Path) -> list[str]:
    return [path.read_text(encoding="utf-8", errors="ignore")]


def load_pages(path: Path) -> list[str]:
    if path.suffix.lower() == ".pdf":
        return _read_pdf(path)
    return _read_text(path)


def discover(root: Path) -> list[Path]:
    if root.is_file():
        return [root]
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED)


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts with the local embedding model."""
    vectors: list[list[float]] = []
    for t in texts:
        resp = ollama.embeddings(model=CONFIG.embed_model, prompt=t)
        vectors.append(resp["embedding"])
    return vectors


def build_collection():
    client = chromadb.PersistentClient(path=CONFIG.chroma_dir)
    # Reset so re-running ingest produces a clean, reproducible index.
    try:
        client.delete_collection(CONFIG.collection)
    except Exception:
        pass
    return client.create_collection(
        CONFIG.collection, metadata={"hnsw:space": "cosine"}
    )


def ingest(root: Path) -> int:
    files = discover(root)
    if not files:
        console.print(f"[red]No supported documents found in {root}[/red]")
        return 0

    console.print(f"Found [bold]{len(files)}[/bold] document(s). Chunking…")
    chunks: list[Chunk] = []
    for f in files:
        rel = f.name
        pages = load_pages(f)
        chunks.extend(
            chunk_document(pages, rel, CONFIG.chunk_size, CONFIG.chunk_overlap)
        )

    if not chunks:
        console.print("[red]Documents contained no extractable text.[/red]")
        return 0

    collection = build_collection()
    console.print(
        f"Embedding [bold]{len(chunks)}[/bold] chunks with "
        f"[cyan]{CONFIG.embed_model}[/cyan] (local)…"
    )
    for c in track(chunks, description="Indexing"):
        vector = embed([c.text])[0]
        collection.add(
            ids=[c.id],
            embeddings=[vector],
            documents=[c.text],
            metadatas=[{"source": c.source, "page": c.page}],
        )

    console.print(
        f"[green]Done.[/green] Indexed {len(chunks)} chunks into "
        f"'{CONFIG.collection}' at {CONFIG.chroma_dir}/"
    )
    return len(chunks)


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/sample_docs")
    ingest(target)
