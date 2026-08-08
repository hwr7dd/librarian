"""LibrarianPipeline: the main entry point.

Wires together a Vectorizer, a VectorStore, an SQLite metadata store, and a
ConflictAgent into a single submit_document() call that a RAG ingestion
job (or the UI/CLI) can use as a drop-in gate in front of the real index.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from librarian.agent.conflict_agent import ConflictAgent
from librarian.core.config import LibrarianConfig, DEFAULT_CONFIG
from librarian.core.models import (
    ConflictAction,
    ConflictClassification,
    Document,
    DocumentStatus,
    IngestResult,
)
from librarian.core.storage import LibrarianStore
from librarian.llm.factory import get_llm_provider
from librarian.vectorizers.factory import get_vectorizer
from librarian.vectorstores.factory import get_vector_store


class LibrarianPipeline:
    def __init__(self, config: Optional[LibrarianConfig] = None):
        self.config = config or DEFAULT_CONFIG
        self.store = LibrarianStore(self.config.db_path)
        self.vectorizer = get_vectorizer(self.config)
        self.vector_store = get_vector_store(self.config, dimensions=self.vectorizer.dimensions)
        self.llm_provider = get_llm_provider(self.config)
        self.agent = ConflictAgent(self.llm_provider, self.config)

    # ---------------- ingestion ----------------

    def submit_document(
        self,
        title: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
        context_texts: Optional[List[str]] = None,
    ) -> IngestResult:
        """Submit a new document to the RAG pipeline through Librarian.

        context_texts: optional freeform strings (e.g. a changelog entry, a
        decision record, an email) that may name one document as
        authoritative over another. These are NOT indexed as documents
        themselves — they're transient evidence for this one decision.
        """
        new_doc = Document.create(title=title, content=content, metadata=metadata)
        context_docs = [Document.create(title=f"context-{i}", content=t) for i, t in enumerate(context_texts or [])]

        vector = self.vectorizer.embed_one(content)
        matches = self.vector_store.query(vector, top_k=self.config.top_k_candidates)
        candidates = []
        for m in matches:
            if m.score < self.config.similarity_threshold:
                continue
            existing = self.store.get_document(m.id)
            if existing is None or existing.status in (DocumentStatus.QUARANTINED, DocumentStatus.REJECTED):
                continue
            candidates.append((existing, m.score))

        if not candidates:
            new_doc.status = DocumentStatus.ACTIVE
            self.store.add_document(new_doc)
            self.vector_store.upsert(new_doc.id, vector, {"title": new_doc.title, "status": new_doc.status.value})
            return IngestResult(
                document=new_doc, conflicts=[], final_action="auto_ingest",
                message="No similar existing documents found above the similarity threshold; ingested directly.",
            )

        conflicts = self.agent.evaluate(new_doc, candidates, context_docs=context_docs)

        final_status, final_action, message = self._apply_conflicts(new_doc, conflicts)
        new_doc.status = final_status
        self.store.add_document(new_doc)
        if final_status in (DocumentStatus.ACTIVE, DocumentStatus.PENDING_REVIEW):
            self.vector_store.upsert(new_doc.id, vector, {"title": new_doc.title, "status": final_status.value})

        for c in conflicts:
            self.store.add_conflict(c)

        return IngestResult(document=new_doc, conflicts=conflicts, final_action=final_action, message=message)

    def _apply_conflicts(self, new_doc: Document, conflicts):
        """Reduce a list of per-candidate ConflictRecords into one status for
        the new document, applying side effects (superseding/quarantining
        existing docs) along the way.
        """
        worst_action = None
        action_priority = {
            ConflictAction.QUARANTINE_NEW: 5,
            ConflictAction.NEEDS_REVIEW: 4,
            ConflictAction.AUTO_RESOLVE: 3,
            ConflictAction.INGEST_AND_SUPERSEDE: 2,
            ConflictAction.QUARANTINE_EXISTING: 2,
            ConflictAction.AUTO_INGEST: 1,
            ConflictAction.DISCARD_DUPLICATE: 1,
        }

        for c in conflicts:
            if c.action == ConflictAction.AUTO_RESOLVE:
                if c.authoritative_doc_id == c.existing_doc_id:
                    # existing doc wins -> new submission is quarantined
                    c.action = ConflictAction.QUARANTINE_NEW
                elif c.authoritative_doc_id == new_doc.id:
                    # new doc wins -> existing is superseded/quarantined
                    self.store.update_document_status(c.existing_doc_id, DocumentStatus.QUARANTINED)
                    c.action = ConflictAction.QUARANTINE_EXISTING
                c.resolved = True
                c.resolution_note = "Auto-resolved from contextual authority signal."
            elif c.action == ConflictAction.INGEST_AND_SUPERSEDE:
                self.store.update_document_status(c.existing_doc_id, DocumentStatus.SUPERSEDED)
                c.resolved = True
                c.resolution_note = "Existing document marked superseded; new document ingested."
            elif c.action == ConflictAction.DISCARD_DUPLICATE:
                c.resolved = True
                c.resolution_note = "Near-duplicate of existing document."

            if worst_action is None or action_priority.get(c.action, 0) > action_priority.get(worst_action, 0):
                worst_action = c.action

        if worst_action in (ConflictAction.QUARANTINE_NEW,):
            return DocumentStatus.QUARANTINED, "quarantine_new", (
                "An existing document was determined authoritative over this submission; "
                "new document quarantined pending review."
            )
        if worst_action == ConflictAction.NEEDS_REVIEW:
            return DocumentStatus.PENDING_REVIEW, "needs_review", (
                "Potential conflict with existing document(s) detected; ingested but flagged for human review."
            )
        if worst_action in (ConflictAction.AUTO_RESOLVE, ConflictAction.QUARANTINE_EXISTING, ConflictAction.INGEST_AND_SUPERSEDE):
            return DocumentStatus.ACTIVE, "ingest_and_supersede", (
                "New document ingested; one or more conflicting existing documents were superseded/quarantined."
            )
        if worst_action == ConflictAction.DISCARD_DUPLICATE:
            return DocumentStatus.REJECTED, "discard_duplicate", "Near-duplicate of an existing document; not re-ingested."

        return DocumentStatus.ACTIVE, "auto_ingest", "Additive relative to existing documents; ingested directly."

    # ---------------- quarantine review ----------------

    def review_quarantine(self, conflict_id: str, keep: str, note: str = "") -> None:
        """Human resolves a NEEDS_REVIEW / QUARANTINE_NEW conflict.

        keep: "new" -> promote the new doc to ACTIVE (and supersede existing)
              "existing" -> keep existing ACTIVE, reject/quarantine the new doc
        """
        conflict = self.store.get_conflict(conflict_id)
        if conflict is None:
            raise ValueError(f"No such conflict: {conflict_id}")

        if keep == "new":
            self.store.update_document_status(conflict.new_doc_id, DocumentStatus.ACTIVE)
            self.store.update_document_status(conflict.existing_doc_id, DocumentStatus.SUPERSEDED)
            new_doc = self.store.get_document(conflict.new_doc_id)
            vector = self.vectorizer.embed_one(new_doc.content)
            self.vector_store.upsert(new_doc.id, vector, {"title": new_doc.title, "status": DocumentStatus.ACTIVE.value})
        elif keep == "existing":
            self.store.update_document_status(conflict.new_doc_id, DocumentStatus.REJECTED)
            self.store.update_document_status(conflict.existing_doc_id, DocumentStatus.ACTIVE)
        else:
            raise ValueError('keep must be "new" or "existing"')

        self.store.resolve_conflict(conflict_id, note or f"Human review: kept {keep}.")

    # ---------------- reads ----------------

    def list_documents(self, status: Optional[DocumentStatus] = None) -> List[Document]:
        return self.store.list_documents(status)

    def list_quarantine(self) -> List:
        return self.store.list_conflicts(unresolved_only=True)

    def list_conflicts(self) -> List:
        return self.store.list_conflicts(unresolved_only=False)
