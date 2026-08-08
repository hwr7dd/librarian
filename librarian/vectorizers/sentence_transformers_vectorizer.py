"""Local, free embedding backend via sentence-transformers.

This is the default so Librarian runs fully offline with no API keys.
"""
from __future__ import annotations

from typing import List

from librarian.vectorizers.base import Vectorizer

_MODEL_CACHE = {}


class SentenceTransformerVectorizer(Vectorizer):
    name = "sentence-transformers"

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError(
                "sentence-transformers is required for the default vectorizer. "
                "Install it with `pip install sentence-transformers`."
            ) from e

        self.model_name = model_name
        if model_name not in _MODEL_CACHE:
            _MODEL_CACHE[model_name] = SentenceTransformer(model_name)
        self._model = _MODEL_CACHE[model_name]
        self._dim = self._model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str]) -> List[List[float]]:
        vecs = self._model.encode(list(texts), normalize_embeddings=True, show_progress_bar=False)
        return [v.tolist() for v in vecs]

    @property
    def dimensions(self) -> int:
        return self._dim
