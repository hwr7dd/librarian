from __future__ import annotations

from librarian.core.config import LibrarianConfig
from librarian.vectorstores.base import VectorStore


def get_vector_store(config: LibrarianConfig, dimensions: int) -> VectorStore:
    if config.vector_store == "chroma":
        from librarian.vectorstores.chroma_store import ChromaVectorStore
        return ChromaVectorStore(path=config.chroma_path, collection_name=config.collection_name)
    if config.vector_store == "lancedb":
        from librarian.vectorstores.lancedb_store import LanceDBVectorStore
        return LanceDBVectorStore(path=config.lancedb_path, table_name=config.collection_name, dimensions=dimensions)
    if config.vector_store == "pinecone":
        from librarian.vectorstores.pinecone_store import PineconeVectorStore
        return PineconeVectorStore(api_key=config.pinecone_api_key, index_name=config.pinecone_index, dimensions=dimensions)
    if config.vector_store == "qdrant":
        from librarian.vectorstores.qdrant_store import QdrantVectorStore
        return QdrantVectorStore(url=config.qdrant_url, api_key=config.qdrant_api_key, collection_name=config.collection_name, dimensions=dimensions)
    if config.vector_store == "weaviate":
        from librarian.vectorstores.weaviate_store import WeaviateVectorStore
        return WeaviateVectorStore(url=config.weaviate_url, api_key=config.weaviate_api_key, class_name=config.collection_name)
    raise ValueError(f"Unknown vector store: {config.vector_store}")
