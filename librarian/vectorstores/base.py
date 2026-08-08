"""Vector store interface. Any vector DB backend implements this."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class VectorMatch:
    id: str
    score: float  # cosine similarity, higher = more similar (0-1 range expected)
    metadata: Dict[str, Any]


class VectorStore(ABC):
    name: str = "base"

    @abstractmethod
    def upsert(self, id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        ...

    @abstractmethod
    def query(self, vector: List[float], top_k: int = 5) -> List[VectorMatch]:
        ...

    @abstractmethod
    def delete(self, id: str) -> None:
        ...
