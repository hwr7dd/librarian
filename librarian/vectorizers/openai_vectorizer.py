"""OpenAI embeddings backend (text-embedding-3-small/large)."""
from __future__ import annotations

from typing import List

from librarian.vectorizers.base import Vectorizer

_DIMS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIVectorizer(Vectorizer):
    name = "openai"

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("openai package required: pip install openai") from e
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for the OpenAI vectorizer.")
        self._client = OpenAI(api_key=api_key)
        self.model = model
        self._dim = _DIMS.get(model, 1536)

    def embed(self, texts: List[str]) -> List[List[float]]:
        resp = self._client.embeddings.create(model=self.model, input=list(texts))
        return [d.embedding for d in resp.data]

    @property
    def dimensions(self) -> int:
        return self._dim
