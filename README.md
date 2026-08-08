<p align="center">
  <img src="assets/logo.svg" width="120" height="120" alt="Librarian logo" />
</p>

<h1 align="center">Librarian</h1>

<p align="center">A framework for RAG document similarity and evaluation.</p>

Librarian is an agentic gate for RAG ingestion pipelines. Before a new document lands in your
knowledge base, Librarian checks whether it conflicts with what's already indexed, scores how
serious the conflict is, and decides what to do about it — ingest it, flag it for a human, or
quarantine it — instead of letting silently-contradicting documents pile up in your vector store.

## How it decides

When a document is submitted, Librarian:

1. Embeds it and searches the vector store for existing documents above a similarity threshold.
2. If nothing similar exists, ingests it immediately.
3. If similar documents exist, an LLM-backed agent compares the new document against each one and
   classifies the relationship:
   - **identical** — near-duplicate, discarded.
   - **additive** — adds information without touching existing facts. Low conflict score (0-25).
     Ingested alongside the existing document.
   - **update** — changes or removes some existing facts, but the documents mostly agree. Mid
     conflict score (26-70). Ingested, and the existing document is marked *superseded*.
   - **contradictory** — the two documents can't both be current at once. High conflict score
     (71-100). Flagged for human review rather than auto-resolved.
   - **contextual_override** — if a context document (changelog, decision record, etc.) was
     submitted alongside the new document and explicitly names one version as authoritative,
     Librarian resolves the conflict automatically: the named document is kept, the other is
     quarantined.
4. If a submission conflicts with multiple existing documents, the single most conservative
   outcome across all of them wins — e.g. one clean auto-resolve and one genuine contradiction
   means the whole submission goes to human review.

Every decision is logged with its classification, score, and the reasoning behind it, and is
visible/reversible from the UI or CLI.

## Architecture

```
librarian/
  core/           Document & ConflictRecord models, config, SQLite metadata store
  vectorizers/    embedding backends: sentence-transformers (default), OpenAI, hashing (offline)
  vectorstores/   vector DB backends: Chroma (default), LanceDB, Pinecone, Qdrant, Weaviate
  llm/            reasoning backends: mock heuristic (default, no API key), Claude, OpenAI, Ollama
  agent/          ConflictAgent (orchestration) + scoring.py (classification -> action rules)
  pipeline/       LibrarianPipeline — the main submit_document() entry point
  integrations/   LangChain retriever/loader hook, LlamaIndex reader/loader hook
  ui/             Streamlit app
  cli.py          command-line interface
```

Every backend (vectorizer, vector store, LLM provider) is a small interface with a factory
(`get_vectorizer`, `get_vector_store`, `get_llm_provider`) that reads `LibrarianConfig`, so
swapping Chroma for Pinecone or the mock reasoner for Claude is a config change, not a code
change.

## Quickstart

```bash
pip install -r requirements.txt          # core deps: sentence-transformers, chromadb, streamlit
streamlit run librarian/ui/app.py        # open the UI
```

With no API keys set, Librarian runs fully offline: local embeddings (sentence-transformers),
a local vector store (Chroma, stored under `./data/chroma`), and a heuristic mock reasoner that
compares documents with field-level diffing and text overlap instead of an LLM call. This is
enough to see the full ingest -> conflict -> quarantine -> review loop work end to end.

For real semantic reasoning, set one of:

```bash
export ANTHROPIC_API_KEY=sk-ant-...      # uses Claude for comparisons
export OPENAI_API_KEY=sk-...             # uses GPT-4o-mini for comparisons
```

Librarian auto-detects which key is set (`LIBRARIAN_LLM_PROVIDER=auto`, the default). Set
`LIBRARIAN_LLM_PROVIDER=mock` explicitly to force the offline heuristic even with a key present.

For local reasoning with no cloud dependency at all, run [Ollama](https://ollama.com) and point
Librarian at it:

```bash
ollama pull llama3.1                     # once, ahead of time
pip install ollama                       # the python client
export LIBRARIAN_LLM_PROVIDER=ollama
export LIBRARIAN_OLLAMA_MODEL=llama3.1   # default; change to whatever you've pulled
# export OLLAMA_HOST=http://localhost:11434  # only needed if Ollama isn't on the default port
```

Ollama is not part of the `auto` detection chain (there's no key to check for — it's a running
server), so it must be selected explicitly with `LIBRARIAN_LLM_PROVIDER=ollama`.

## Running with Docker (+ your local Ollama)

This spins up the Streamlit UI in a container, pre-loaded with the local embedding model, and
configured to reason against Ollama running on your host machine — nothing but the Ollama call
leaves the container.

```bash
ollama pull llama3.1        # make sure the model is pulled on your host first
docker compose up --build
```

Then open http://localhost:8501.

- Data (SQLite metadata + Chroma vectors) persists to `./data` on your host via a bind mount, so
  it survives container restarts/rebuilds.
- `OLLAMA_HOST` defaults to `http://host.docker.internal:11434`, which reaches Ollama on your host
  from inside the container. This works out of the box with Docker Desktop (Mac/Windows); the
  `extra_hosts: host.docker.internal:host-gateway` entry in `docker-compose.yml` makes it resolve
  on Linux too (Docker 20.10+). If your Ollama runs elsewhere, override it:
  ```bash
  OLLAMA_HOST=http://192.168.1.50:11434 docker compose up --build
  ```
- To use a different model than `llama3.1`, either `ollama pull <model>` and run
  `LIBRARIAN_OLLAMA_MODEL=<model> docker compose up --build`, or edit the default in
  `docker-compose.yml`.
- To fall back to the offline heuristic reasoner instead of Ollama (e.g. to test without a model
  pulled), run `LIBRARIAN_LLM_PROVIDER=mock docker compose up --build`.
- `docker compose down` stops it; add `-v` only if you also want to discard the named volumes
  (the bind-mounted `./data` folder is untouched either way — remove it manually if you want a
  clean slate).

Try the CLI:

```bash
python -m librarian.cli ingest --title "Orders ERD v2" --file orders_erd_v2.txt
python -m librarian.cli quarantine
python -m librarian.cli resolve cfl_xxxxxxxx --keep new
```

Or run the scripted walkthrough (additive / update / contradictory / contextual-override
scenarios) directly:

```bash
python scripts/demo.py
```

`examples/bakery/` has a hand-written three-document test case (initial → additive-only →
changes-existing-info) if you want something smaller and readable to try in the UI or CLI first:

```bash
python -m librarian.cli ingest --title "Sunrise Bakery v1" --file examples/bakery/01_initial.md
python -m librarian.cli ingest --title "Menu additions" --file examples/bakery/02_additive.md
python -m librarian.cli ingest --title "Spring update" --file examples/bakery/03_update.md
```

## Configuration

Everything is set via environment variables (see `librarian/core/config.py` for the full list
and defaults):

| Variable | Default | Purpose |
|---|---|---|
| `LIBRARIAN_VECTORIZER` | `sentence-transformers` | `sentence-transformers` \| `openai` \| `hashing` |
| `LIBRARIAN_VECTOR_STORE` | `chroma` | `chroma` \| `lancedb` \| `pinecone` \| `qdrant` \| `weaviate` |
| `LIBRARIAN_LLM_PROVIDER` | `auto` | `auto` \| `mock` \| `anthropic` \| `openai` \| `ollama` |
| `LIBRARIAN_SIMILARITY_THRESHOLD` | `0.60` | min cosine similarity to consider a doc a conflict candidate |
| `LIBRARIAN_ADDITIVE_MAX` | `25` | conflict-score ceiling for auto-ingesting as additive |
| `LIBRARIAN_UPDATE_MAX` | `70` | conflict-score ceiling for auto-superseding as an update |
| `LIBRARIAN_LANCEDB_PATH` | `./data/lancedb` | local disk path for the LanceDB table |
| `OLLAMA_HOST` / `LIBRARIAN_OLLAMA_MODEL` | `http://localhost:11434` / `llama3.1` | local Ollama server + model |
| `PINECONE_API_KEY`, `QDRANT_URL`, `WEAVIATE_URL`, ... | — | backend-specific credentials |

Scores above `LIBRARIAN_UPDATE_MAX` are always routed to human review rather than auto-resolved —
Librarian never silently overwrites an existing document on a high-conflict-score judgment call.

## Plugging into an existing RAG pipeline

**LangChain**

```python
from librarian.pipeline.ingest import LibrarianPipeline
from librarian.integrations.langchain_integration import ingest_langchain_documents, LibrarianRetriever

pipeline = LibrarianPipeline()
results = ingest_langchain_documents(pipeline, my_langchain_docs)   # gate ingestion through Librarian
retriever = LibrarianRetriever(pipeline, k=5)                       # only ever returns ACTIVE docs
```

**LlamaIndex**

```python
from librarian.integrations.llamaindex_integration import ingest_llamaindex_documents, active_documents_as_llamaindex

results = ingest_llamaindex_documents(pipeline, my_llamaindex_docs)
index_ready_docs = active_documents_as_llamaindex(pipeline)   # de-conflicted set to build/refresh an index from
```

Both integrations are lazy-imported — `pip install langchain-core` / `pip install llama-index`
only if you use them; the rest of Librarian has no dependency on either.

## Notes on the mock reasoner

`llm/mock_provider.py` is a genuinely useful offline default, not just a stub: it extracts
`field: value` lines (common in ERDs/specs/configs), diffs them between documents, and scores
conflicts based on how many shared fields disagree. For context-document authority resolution, it
requires both the pattern (e.g. "supersedes", "deprecated") and the specific document's title to
co-occur in the same clause, so it won't falsely flag unrelated documents. It's deliberately
conservative — anything it can't confidently classify is routed to `needs_review` rather than
guessed. For prose-heavy or nuanced documents, switch to the Claude or OpenAI provider for real
semantic comparison.

## Status model

`active` (live, retrievable) · `pending_review` (ingested but flagged) · `quarantined` (held back
entirely) · `superseded` (was active, replaced) · `rejected` (reviewed and discarded).
