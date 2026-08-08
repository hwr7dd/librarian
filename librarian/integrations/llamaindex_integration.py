"""LlamaIndex integration.

Provides a hook to route LlamaIndex Document/Node objects through
Librarian before they're added to a real LlamaIndex index, and a helper to
build a filtered-to-ACTIVE list of llama_index Documents for building an
index from what Librarian currently considers current/non-conflicting.
"""
from __future__ import annotations

from typing import Any, List, Optional

from librarian.core.models import DocumentStatus
from librarian.pipeline.ingest import LibrarianPipeline


def ingest_llamaindex_documents(
    pipeline: LibrarianPipeline,
    li_documents: List[Any],
    context_texts: Optional[List[str]] = None,
):
    """Run a list of llama_index Document objects through Librarian.

    Returns the list of IngestResult objects. Uses doc_id/id_ as the title
    when present, otherwise a generated title.
    """
    results = []
    for i, li_doc in enumerate(li_documents):
        title = getattr(li_doc, "doc_id", None) or getattr(li_doc, "id_", None) or f"document-{i}"
        content = li_doc.text if hasattr(li_doc, "text") else str(li_doc)
        metadata = dict(getattr(li_doc, "metadata", {}) or {})
        result = pipeline.submit_document(title=str(title), content=content, metadata=metadata, context_texts=context_texts)
        results.append(result)
    return results


def active_documents_as_llamaindex(pipeline: LibrarianPipeline):
    """Build llama_index Document objects for everything Librarian currently
    considers ACTIVE — i.e. the safe, de-conflicted set to build/refresh a
    LlamaIndex index from.
    """
    try:
        from llama_index.core import Document as LIDocument
    except ImportError as e:
        raise ImportError("llama-index is required: pip install llama-index") from e

    docs = pipeline.list_documents(status=DocumentStatus.ACTIVE)
    return [LIDocument(text=d.content, doc_id=d.id, metadata={**d.metadata, "title": d.title}) for d in docs]
