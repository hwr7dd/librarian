"""LangChain integration.

Two things are provided:

1. LibrarianIngestLoader — wraps any langchain loader/splitter output so
   documents flow through Librarian's conflict check before they land in
   your real vector store.
2. LibrarianRetriever — a langchain-compatible retriever that only ever
   returns documents Librarian currently considers ACTIVE, so quarantined
   or superseded content never reaches your RAG chain even if it's still
   sitting in the underlying vector DB.

Both are lazy-import: langchain is not a hard dependency of librarian.
"""
from __future__ import annotations

from typing import Any, List, Optional

from librarian.core.models import DocumentStatus
from librarian.pipeline.ingest import LibrarianPipeline


def ingest_langchain_documents(
    pipeline: LibrarianPipeline,
    lc_documents: List[Any],
    title_field: str = "source",
    context_texts: Optional[List[str]] = None,
):
    """Run a list of langchain Document objects through Librarian.

    Each langchain Document's `.page_content` becomes the submission body;
    `.metadata[title_field]` (falling back to a generated title) becomes
    the title. Returns the list of IngestResult objects.
    """
    results = []
    for i, lc_doc in enumerate(lc_documents):
        title = lc_doc.metadata.get(title_field) or f"document-{i}"
        result = pipeline.submit_document(
            title=str(title),
            content=lc_doc.page_content,
            metadata=dict(lc_doc.metadata),
            context_texts=context_texts,
        )
        results.append(result)
    return results


class LibrarianRetriever:
    """A minimal langchain BaseRetriever-compatible class.

    Subclasses langchain's BaseRetriever if langchain is installed;
    otherwise raises on first use so importing this module never breaks a
    langchain-free install.
    """

    def __init__(self, pipeline: LibrarianPipeline, k: int = 5):
        try:
            from langchain_core.retrievers import BaseRetriever  # noqa: F401
        except ImportError as e:
            raise ImportError("langchain-core is required for LibrarianRetriever: pip install langchain-core") from e
        self.pipeline = pipeline
        self.k = k

    def get_relevant_documents(self, query: str):
        from langchain_core.documents import Document as LCDocument

        vector = self.pipeline.vectorizer.embed_one(query)
        matches = self.pipeline.vector_store.query(vector, top_k=self.k * 3)  # over-fetch, then filter by status
        out = []
        for m in matches:
            doc = self.pipeline.store.get_document(m.id)
            if doc is None or doc.status != DocumentStatus.ACTIVE:
                continue
            out.append(LCDocument(page_content=doc.content, metadata={**doc.metadata, "librarian_id": doc.id, "score": m.score}))
            if len(out) >= self.k:
                break
        return out

    async def aget_relevant_documents(self, query: str):
        return self.get_relevant_documents(query)
