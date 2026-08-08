"""Vectorizer interface. Any embedding backend implements this."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class Vectorizer(ABC):
    name: str = "base"

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """Return one embedding vector per input text."""

    def embed_one(self, text: str) -> List[float]:
        return self.embed([text])[0]

    @property
    @abstractmethod
    def dimensions(self) -> int:
        ...
