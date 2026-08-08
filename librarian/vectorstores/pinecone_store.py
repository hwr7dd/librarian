"""Pinecone vector store adapter (managed, cloud-hosted)."""
from __future__ import annotations

from typing import Any, Dict, List

from librarian.vectorstores.base import VectorMatch, VectorStore


class PineconeVectorStore(VectorStore):
    name = "pinecone"

    def __init__(self, api_key: str, index_name: str, dimensions: int):
        try:
            from pinecone import Pinecone, ServerlessSpec
        except ImportError as e:
            raise ImportError("pinecone-client is required: pip install pinecone-client") from e
        if not api_key:
            raise ValueError("PINECONE_API_KEY is required for the Pinecone vector store.")

        pc = Pinecone(api_key=api_key)
        existing = [i["name"] for i in pc.list_indexes()]
        if index_name not in existing:
            pc.create_index(
                name=index_name,
                dimension=dimensions,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
        self._index = pc.Index(index_name)

    def upsert(self, id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        clean_meta = {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))}
        self._index.upsert(vectors=[{"id": id, "values": vector, "metadata": clean_meta}])

    def query(self, vector: List[float], top_k: int = 5) -> List[VectorMatch]:
        res = self._index.query(vector=vector, top_k=top_k, include_metadata=True)
        return [
            VectorMatch(id=m["id"], score=float(m["score"]), metadata=m.get("metadata") or {})
            for m in res.get("matches", [])
        ]

    def delete(self, id: str) -> None:
        self._index.delete(ids=[id])
