"""Qdrant vector store adapter (self-hostable via Docker, or Qdrant Cloud)."""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List

from librarian.vectorstores.base import VectorMatch, VectorStore


def _to_point_id(id: str) -> str:
    # Qdrant point IDs must be UUID or unsigned int; derive a stable UUID from our string id.
    import uuid
    return str(uuid.UUID(hashlib.md5(id.encode()).hexdigest()))


class QdrantVectorStore(VectorStore):
    name = "qdrant"

    def __init__(self, url: str, api_key: str, collection_name: str, dimensions: int):
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams
        except ImportError as e:
            raise ImportError("qdrant-client is required: pip install qdrant-client") from e

        self._client = QdrantClient(url=url, api_key=api_key or None)
        self._collection = collection_name
        if not self._client.collection_exists(collection_name):
            self._client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(size=dimensions, distance=Distance.COSINE),
            )

    def upsert(self, id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        from qdrant_client.models import PointStruct
        clean_meta = {**metadata, "_librarian_id": id}
        self._client.upsert(
            collection_name=self._collection,
            points=[PointStruct(id=_to_point_id(id), vector=vector, payload=clean_meta)],
        )

    def query(self, vector: List[float], top_k: int = 5) -> List[VectorMatch]:
        res = self._client.search(collection_name=self._collection, query_vector=vector, limit=top_k)
        return [
            VectorMatch(id=p.payload.get("_librarian_id", str(p.id)), score=float(p.score), metadata=p.payload or {})
            for p in res
        ]

    def delete(self, id: str) -> None:
        self._client.delete(collection_name=self._collection, points_selector=[_to_point_id(id)])
