"""Retrieval-augmented generation with inline source citations.

The model is instructed to answer ONLY from the retrieved context and to cite
each claim with a [n] marker that maps back to a real document + page. If the
context does not contain the answer, it is told to say so rather than guess —
the same auditability constraint used in regulated, on-prem deployments.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import ollama

from .config import CONFIG
from .retriever import Passage, Retriever

SYSTEM_PROMPT = """You are a careful assistant that answers strictly from the \
provided context. Rules:
- Use ONLY the numbered context passages. Do not rely on outside knowledge.
- Cite every factual sentence with the passage number(s) in square brackets, e.g. [1].
- If the context does not contain the answer, reply that the information is not \
available in the provided documents.
- Answer in the SAME language as the user's question (Arabic or English)."""


@dataclass
class Answer:
    text: str
    passages: list[Passage]

    def cited_sources(self) -> list[str]:
        """Distinct sources actually referenced by a [n] marker in the answer."""
        used = {int(n) for n in re.findall(r"\[(\d+)\]", self.text)}
        out: list[str] = []
        for i, p in enumerate(self.passages, start=1):
            if i in used:
                out.append(f"[{i}] {p.source} (p.{p.page})")
        return out


def _format_context(passages: list[Passage]) -> str:
    blocks = []
    for i, p in enumerate(passages, start=1):
        blocks.append(f"[{i}] (source: {p.source}, page {p.page})\n{p.text}")
    return "\n\n".join(blocks)


class RagAssistant:
    def __init__(self) -> None:
        self.retriever = Retriever()

    def ask(self, question: str, top_k: int | None = None) -> Answer:
        passages = self.retriever.search(question, top_k=top_k)
        context = _format_context(passages)
        user = f"Context:\n{context}\n\nQuestion: {question}"
        resp = ollama.chat(
            model=CONFIG.chat_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            options={"temperature": 0.1},
        )
        return Answer(text=resp["message"]["content"].strip(), passages=passages)
