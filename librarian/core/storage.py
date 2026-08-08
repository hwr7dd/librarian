"""SQLite-backed metadata store for documents and conflict records.

The vector store holds embeddings; this store holds everything else
(status, full text, conflict history, review state) and is the source of
truth the UI/CLI reads from.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import List, Optional

from librarian.core.models import (
    ConflictAction,
    ConflictClassification,
    ConflictRecord,
    Document,
    DocumentStatus,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS conflicts (
    id TEXT PRIMARY KEY,
    new_doc_id TEXT NOT NULL,
    existing_doc_id TEXT NOT NULL,
    similarity REAL NOT NULL,
    classification TEXT NOT NULL,
    conflict_score REAL NOT NULL,
    reasoning TEXT NOT NULL,
    action TEXT NOT NULL,
    context_doc_ids TEXT NOT NULL,
    authoritative_doc_id TEXT,
    created_at REAL NOT NULL,
    resolved INTEGER NOT NULL,
    resolution_note TEXT NOT NULL
);
"""


class LibrarianStore:
    def __init__(self, db_path: str):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        # MEMORY journal mode avoids relying on filesystem features (fcntl
        # locking, mmap) that some network/FUSE-backed mounts don't fully
        # support, at the cost of slightly weaker crash-safety guarantees —
        # an acceptable trade-off for this metadata store.
        self._conn.execute("PRAGMA journal_mode=MEMORY")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ---------------- documents ----------------

    def add_document(self, doc: Document) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO documents (id, title, content, metadata, status, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (doc.id, doc.title, doc.content, json.dumps(doc.metadata), doc.status.value,
                 doc.created_at, doc.updated_at),
            )
            self._conn.commit()

    def get_document(self, doc_id: str) -> Optional[Document]:
        cur = self._conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,))
        row = cur.fetchone()
        return self._row_to_document(row) if row else None

    def list_documents(self, status: Optional[DocumentStatus] = None) -> List[Document]:
        if status:
            cur = self._conn.execute("SELECT * FROM documents WHERE status = ? ORDER BY created_at DESC", (status.value,))
        else:
            cur = self._conn.execute("SELECT * FROM documents ORDER BY created_at DESC")
        return [self._row_to_document(r) for r in cur.fetchall()]

    def update_document_status(self, doc_id: str, status: DocumentStatus) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE documents SET status = ?, updated_at = ? WHERE id = ?",
                (status.value, __import__("time").time(), doc_id),
            )
            self._conn.commit()

    def _row_to_document(self, row) -> Document:
        cols = [c[1] for c in self._conn.execute("PRAGMA table_info(documents)").fetchall()]
        d = dict(zip(cols, row))
        return Document(
            id=d["id"], title=d["title"], content=d["content"],
            metadata=json.loads(d["metadata"]), status=DocumentStatus(d["status"]),
            created_at=d["created_at"], updated_at=d["updated_at"],
        )

    # ---------------- conflicts ----------------

    def add_conflict(self, c: ConflictRecord) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO conflicts (id, new_doc_id, existing_doc_id, similarity, classification, "
                "conflict_score, reasoning, action, context_doc_ids, authoritative_doc_id, created_at, "
                "resolved, resolution_note) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (c.id, c.new_doc_id, c.existing_doc_id, c.similarity, c.classification.value,
                 c.conflict_score, c.reasoning, c.action.value, json.dumps(c.context_doc_ids),
                 c.authoritative_doc_id, c.created_at, int(c.resolved), c.resolution_note),
            )
            self._conn.commit()

    def list_conflicts(self, unresolved_only: bool = False) -> List[ConflictRecord]:
        if unresolved_only:
            cur = self._conn.execute("SELECT * FROM conflicts WHERE resolved = 0 ORDER BY created_at DESC")
        else:
            cur = self._conn.execute("SELECT * FROM conflicts ORDER BY created_at DESC")
        return [self._row_to_conflict(r) for r in cur.fetchall()]

    def get_conflict(self, conflict_id: str) -> Optional[ConflictRecord]:
        cur = self._conn.execute("SELECT * FROM conflicts WHERE id = ?", (conflict_id,))
        row = cur.fetchone()
        return self._row_to_conflict(row) if row else None

    def resolve_conflict(self, conflict_id: str, note: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE conflicts SET resolved = 1, resolution_note = ? WHERE id = ?",
                (note, conflict_id),
            )
            self._conn.commit()

    def _row_to_conflict(self, row) -> ConflictRecord:
        cols = [c[1] for c in self._conn.execute("PRAGMA table_info(conflicts)").fetchall()]
        d = dict(zip(cols, row))
        return ConflictRecord(
            id=d["id"], new_doc_id=d["new_doc_id"], existing_doc_id=d["existing_doc_id"],
            similarity=d["similarity"], classification=ConflictClassification(d["classification"]),
            conflict_score=d["conflict_score"], reasoning=d["reasoning"],
            action=ConflictAction(d["action"]), context_doc_ids=json.loads(d["context_doc_ids"]),
            authoritative_doc_id=d["authoritative_doc_id"], created_at=d["created_at"],
            resolved=bool(d["resolved"]), resolution_note=d["resolution_note"],
        )
