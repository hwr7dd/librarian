"""Weaviate vector store adapter."""
from __future__ import annotations

from typing import Any, Dict, List

from librarian.vectorstores.base import VectorMatch, VectorStore


class WeaviateVectorStore(VectorStore):
    name = "weaviate"

    def __init__(self, url: str, api_key: str, class_name: str = "LibrarianDocument"):
        try:
            import weaviate
        except ImportError as e:
            raise ImportError("weaviate-client is required: pip install weaviate-client") from e

        auth = weaviate.auth.AuthApiKey(api_key) if api_key else None
        self._client = weaviate.connect_to_custom(
            http_host=url.split("://")[-1].split(":")[0],
            http_port=int(url.split(":")[-1]) if ":" in url.split("://")[-1] else 8080,
            http_secure=url.startswith("https"),
            grpc_host=url.split("://")[-1].split(":")[0],
            grpc_port=50051,
            grpc_secure=url.startswith("https"),
            auth_credentials=auth,
        )
        self._class_name = class_name
        if not self._client.collections.exists(class_name):
            self._client.collections.create(name=class_name)
        self._collection = self._client.collections.get(class_name)

    def upsert(self, id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        import uuid
        wid = str(uuid.uuid5(uuid.NAMESPACE_DNS, id))
        self._collection.data.insert(properties={**metadata, "_librarian_id": id}, vector=vector, uuid=wid)

    def query(self, vector: List[float], top_k: int = 5) -> List[VectorMatch]:
        from weaviate.classes.query import MetadataQuery
        res = self._collection.query.near_vector(near_vector=vector, limit=top_k, return_metadata=MetadataQuery(distance=True))
        matches = []
        for o in res.objects:
            similarity = 1.0 - (o.metadata.distance or 0.0)
            matches.append(VectorMatch(id=o.properties.get("_librarian_id", str(o.uuid)), score=similarity, metadata=o.properties))
        return matches

    def delete(self, id: str) -> None:
        import uuid
        wid = str(uuid.uuid5(uuid.NAMESPACE_DNS, id))
        self._collection.data.delete_by_id(wid)
