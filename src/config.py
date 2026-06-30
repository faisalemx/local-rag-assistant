"""Central configuration, loaded from environment / .env.

Keeping every tunable in one place makes the rest of the codebase free of
magic numbers and easy to point at a different model or corpus.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    ollama_host: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    chat_model: str = os.getenv("CHAT_MODEL", "llama3.1:8b")
    embed_model: str = os.getenv("EMBED_MODEL", "nomic-embed-text")
    chroma_dir: str = os.getenv("CHROMA_DIR", ".chroma")
    collection: str = os.getenv("COLLECTION", "documents")
    top_k: int = int(os.getenv("TOP_K", "5"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "900"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))


CONFIG = Config()
