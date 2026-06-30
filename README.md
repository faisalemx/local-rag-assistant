# Local RAG Assistant 🛡️

A fully **on-premise**, **bilingual (Arabic / English)**, **source-cited**
retrieval-augmented generation (RAG) assistant. It answers questions grounded in
your own documents — manuals, policies, reports — and cites the exact source and
page for every claim. No data ever leaves the machine, and there are no API keys
or per-token costs: the LLM and the embeddings both run locally via
[Ollama](https://ollama.com).

> **Why this exists.** In regulated and privacy-sensitive environments you often
> can't send internal documents to a cloud LLM. This project shows the pattern I
> use to deliver useful AI *without* that trade-off: open-source models, local
> inference, auditable citations, zero licensing cost.

---

## What it demonstrates

- **On-prem LLM + RAG** end to end (ingest → embed → retrieve → grounded answer)
- **Auditability**: every answer carries inline `[n]` citations mapped to a real
  document + page; the model is constrained to say *"not in the documents"*
  rather than hallucinate
- **Bilingual** handling — answers in the language of the question, and a chunker
  that respects Arabic punctuation and never splits inside a word
- **Zero cost / zero data egress** — Ollama for both chat and embeddings,
  ChromaDB for a local vector store
- Clean, testable architecture (pure chunking layer with unit tests)

## Architecture

```mermaid
flowchart LR
    A[Documents<br/>PDF / MD / TXT] --> B[Chunker<br/>overlap, boundary-aware]
    B --> C[Embeddings<br/>Ollama: nomic-embed-text]
    C --> D[(ChromaDB<br/>local vector store)]
    Q[User question<br/>AR / EN] --> E[Embed query]
    E --> D
    D --> F[Top-k passages]
    F --> G[LLM answer<br/>Ollama: llama3.1]
    G --> H[Answer + [n] citations]
```

## Quick start

```bash
# 1. Install Ollama (https://ollama.com) and pull the models
ollama pull llama3.1:8b
ollama pull nomic-embed-text

# 2. Set up the project
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env

# 3. Index the sample documents (or point it at your own folder)
python -m src.ingest data/sample_docs

# 4. Ask questions
python -m src.app
```

Example session:

```
? What is the target for On-Time Performance?
The target for On-Time Performance (OTP) is 95% [1].

Sources:
  [1] sample_safety_policy.md (p.1)

? ما هي مدة الإبلاغ عن الحوادث؟
يجب الإبلاغ عن جميع الحوادث التشغيلية خلال 30 دقيقة من وقوعها [1].

Sources:
  [1] sample_safety_policy.md (p.1)
```

> 📸 *Add a screenshot or short GIF of a real session here — it's the single most
> effective thing on the page for a recruiter skimming the repo.*

## Using your own documents

Drop `.pdf`, `.md`, or `.txt` files into any folder and ingest it:

```bash
python -m src.ingest /path/to/your/manuals
```

The `data/docs/` folder is git-ignored so your corpus never gets committed.

## Configuration

All knobs live in `.env` (see `.env.example`): model names, `TOP_K`,
`CHUNK_SIZE`, `CHUNK_OVERLAP`, and the vector-store path. Swap `CHAT_MODEL` for
any model your hardware can run.

## Tests

```bash
pip install pytest
pytest
```

The chunking layer is pure and fully unit-tested; the retrieval/generation layers
are thin wrappers over Ollama and ChromaDB.

## Project layout

```
src/
  config.py      # env-driven configuration
  chunking.py    # boundary-aware, bilingual splitter (pure, tested)
  ingest.py      # load docs -> chunk -> embed -> ChromaDB
  retriever.py   # semantic search over the local store
  rag.py         # grounded answer + citation extraction
  app.py         # interactive CLI
tests/
  test_chunking.py
```

## License

MIT — see notes in the repo. Built as a portfolio demonstration of on-prem,
privacy-preserving AI.
