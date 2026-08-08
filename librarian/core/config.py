"""Central configuration for Librarian.

Everything is overridable via environment variables so the same code works
in a zero-config local demo (Chroma + sentence-transformers + heuristic
mock LLM) and in a "real" deployment (Pinecone/Qdrant + OpenAI + Claude).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _env_float(name: str, default: float) -> float:
    val = os.environ.get(name)
    return float(val) if val is not None else default


@dataclass
class LibrarianConfig:
    # --- storage ---
    db_path: str = field(default_factory=lambda: _env("LIBRARIAN_DB_PATH", "./data/librarian.db"))

    # --- vectorizer ---
    # one of: "sentence-transformers", "openai"
    vectorizer: str = field(default_factory=lambda: _env("LIBRARIAN_VECTORIZER", "sentence-transformers"))
    embedding_model: str = field(default_factory=lambda: _env("LIBRARIAN_EMBEDDING_MODEL", "all-MiniLM-L6-v2"))
    openai_embedding_model: str = field(default_factory=lambda: _env("LIBRARIAN_OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))

    # --- vector store ---
    # one of: "chroma", "lancedb", "pinecone", "qdrant", "weaviate"
    vector_store: str = field(default_factory=lambda: _env("LIBRARIAN_VECTOR_STORE", "chroma"))
    chroma_path: str = field(default_factory=lambda: _env("LIBRARIAN_CHROMA_PATH", "./data/chroma"))
    collection_name: str = field(default_factory=lambda: _env("LIBRARIAN_COLLECTION", "librarian_documents"))

    # LanceDB — embedded, disk-backed, no server required (like Chroma).
    lancedb_path: str = field(default_factory=lambda: _env("LIBRARIAN_LANCEDB_PATH", "./data/lancedb"))

    pinecone_api_key: str = field(default_factory=lambda: _env("PINECONE_API_KEY", ""))
    pinecone_index: str = field(default_factory=lambda: _env("LIBRARIAN_PINECONE_INDEX", "librarian"))

    qdrant_url: str = field(default_factory=lambda: _env("QDRANT_URL", "http://localhost:6333"))
    qdrant_api_key: str = field(default_factory=lambda: _env("QDRANT_API_KEY", ""))

    weaviate_url: str = field(default_factory=lambda: _env("WEAVIATE_URL", "http://localhost:8080"))
    weaviate_api_key: str = field(default_factory=lambda: _env("WEAVIATE_API_KEY", ""))

    # --- LLM reasoning provider ---
    # one of: "mock", "anthropic", "openai", "ollama"
    llm_provider: str = field(default_factory=lambda: _env("LIBRARIAN_LLM_PROVIDER", "auto"))
    anthropic_api_key: str = field(default_factory=lambda: _env("ANTHROPIC_API_KEY", ""))
    anthropic_model: str = field(default_factory=lambda: _env("LIBRARIAN_ANTHROPIC_MODEL", "claude-sonnet-4-5"))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: _env("LIBRARIAN_OPENAI_MODEL", "gpt-4o-mini"))

    # Ollama — local LLM reasoning, no API key, nothing leaves the machine.
    # Not part of the "auto" detection chain below (there's no reliable way
    # to tell a server is running without a network probe); select it
    # explicitly with LIBRARIAN_LLM_PROVIDER=ollama.
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: _env("LIBRARIAN_OLLAMA_MODEL", "llama3.1"))

    # --- conflict detection thresholds ---
    # Minimum cosine similarity for a pre-existing document to be considered
    # a "candidate" that the new submission might conflict/overlap with.
    similarity_threshold: float = field(default_factory=lambda: _env_float("LIBRARIAN_SIMILARITY_THRESHOLD", 0.60))
    top_k_candidates: int = field(default_factory=lambda: int(_env("LIBRARIAN_TOP_K", "5")))

    # Score bands (0-100) used by the decision engine. See agent/scoring.py.
    additive_max_score: float = field(default_factory=lambda: _env_float("LIBRARIAN_ADDITIVE_MAX", 25))
    update_max_score: float = field(default_factory=lambda: _env_float("LIBRARIAN_UPDATE_MAX", 70))
    # anything above update_max_score is treated as CONTRADICTORY

    def resolved_llm_provider(self) -> str:
        if self.llm_provider != "auto":
            return self.llm_provider
        if self.anthropic_api_key:
            return "anthropic"
        if self.openai_api_key:
            return "openai"
        return "mock"


DEFAULT_CONFIG = LibrarianConfig()
