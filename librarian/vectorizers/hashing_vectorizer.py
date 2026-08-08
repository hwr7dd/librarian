"""Zero-dependency embedding fallback (feature hashing / "hashing trick").

Useful for fully offline environments or CI where pulling down torch +
a sentence-transformers model isn't practical. Captures bag-of-words /
shared-vocabulary similarity reasonably well for structured or technical
text (ERDs, specs, configs) but is not semantic like a real embedding
model — prefer SentenceTransformerVectorizer or OpenAIVectorizer for
anything where paraphrase-level similarity matters.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import List

from librarian.vectorizers.base import Vectorizer

_TOKEN_RE = re.compile(r"[a-z0-9]+")


class HashingVectorizer(Vectorizer):
    name = "hashing"

    def __init__(self, dimensions: int = 512):
        self._dim = dimensions

    def embed(self, texts: List[str]) -> List[List[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> List[float]:
        vec = [0.0] * self._dim
        tokens = _TOKEN_RE.findall(text.lower())
        for tok in tokens:
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            idx = h % self._dim
            sign = 1.0 if (h // self._dim) % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    @property
    def dimensions(self) -> int:
        return self._dim
