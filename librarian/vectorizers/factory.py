from __future__ import annotations

from librarian.core.config import LibrarianConfig
from librarian.vectorizers.base import Vectorizer


def get_vectorizer(config: LibrarianConfig) -> Vectorizer:
    if config.vectorizer == "sentence-transformers":
        from librarian.vectorizers.sentence_transformers_vectorizer import SentenceTransformerVectorizer
        return SentenceTransformerVectorizer(model_name=config.embedding_model)
    if config.vectorizer == "hashing":
        from librarian.vectorizers.hashing_vectorizer import HashingVectorizer
        return HashingVectorizer()
    if config.vectorizer == "openai":
        from librarian.vectorizers.openai_vectorizer import OpenAIVectorizer
        return OpenAIVectorizer(api_key=config.openai_api_key, model=config.openai_embedding_model)
    raise ValueError(f"Unknown vectorizer: {config.vectorizer}")
