"""Semantic retrieval over the local ChromaDB collection."""
from __future__ import annotations

from dataclasses import dataclass

import chromadb
import ollama

from .config import CONFIG


@dataclass
class Passage:
    text: str
    source: str
    page: int
    score: float


class Retriever:
    def __init__(self) -> None:
        client = chromadb.PersistentClient(path=CONFIG.chroma_dir)
        self.collection = client.get_collection(CONFIG.collection)

    def search(self, query: str, top_k: int | None = None) -> list[Passage]:
        k = top_k or CONFIG.top_k
        q_vec = ollama.embeddings(model=CONFIG.embed_model, prompt=query)["embedding"]
        res = self.collection.query(
            query_embeddings=[q_vec],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        passages: list[Passage] = []
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for text, meta, dist in zip(docs, metas, dists):
            passages.append(
                Passage(
                    text=text,
                    source=str(meta.get("source", "?")),
                    page=int(meta.get("page", 0)),
                    score=1.0 - float(dist),  # cosine distance -> similarity
                )
            )
        return passages
