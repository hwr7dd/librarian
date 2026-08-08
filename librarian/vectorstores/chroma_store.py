"""Local, embedded vector store via Chroma. Default backend, no server needed."""
from __future__ import annotations

from typing import Any, Dict, List

from librarian.vectorstores.base import VectorMatch, VectorStore


class ChromaVectorStore(VectorStore):
    name = "chroma"

    def __init__(self, path: str, collection_name: str):
        try:
            import chromadb
        except ImportError as e:
            raise ImportError("chromadb is required: pip install chromadb") from e

        self._client = chromadb.PersistentClient(path=path)
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, id: str, vector: List[float], metadata: Dict[str, Any]) -> None:
        # Chroma metadata values must be str/int/float/bool.
        clean_meta = {k: v for k, v in metadata.items() if isinstance(v, (str, int, float, bool))}
        self._collection.upsert(ids=[id], embeddings=[vector], metadatas=[clean_meta])

    def query(self, vector: List[float], top_k: int = 5) -> List[VectorMatch]:
        if self._collection.count() == 0:
            return []
        top_k = min(top_k, self._collection.count())
        res = self._collection.query(query_embeddings=[vector], n_results=top_k)
        matches = []
        ids = res.get("ids", [[]])[0]
        distances = res.get("distances", [[]])[0]
        metadatas = res.get("metadatas", [[]])[0]
        for i, dist in zip(ids, distances):
            pass
        for doc_id, dist, meta in zip(ids, distances, metadatas):
            # cosine distance -> similarity
            similarity = 1.0 - dist
            matches.append(VectorMatch(id=doc_id, score=similarity, metadata=meta or {}))
        return matches

    def delete(self, id: str) -> None:
        self._collection.delete(ids=[id])
