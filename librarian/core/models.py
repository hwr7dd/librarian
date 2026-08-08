"""Core data types shared across the Librarian framework."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def now() -> float:
    return time.time()


class DocumentStatus(str, Enum):
    ACTIVE = "active"                # live in the RAG index, safe to retrieve
    PENDING_REVIEW = "pending_review"  # ingested but flagged, awaiting human review
    QUARANTINED = "quarantined"      # held back from the RAG index entirely
    SUPERSEDED = "superseded"        # was active, replaced by a newer/authoritative doc
    REJECTED = "rejected"            # reviewed and discarded


class ConflictClassification(str, Enum):
    IDENTICAL = "identical"              # near-duplicate, nothing new
    ADDITIVE = "additive"                # new doc adds info, does not touch existing facts
    UPDATE = "update"                    # new doc changes/removes some existing facts
    CONTRADICTORY = "contradictory"      # new doc factually conflicts with existing doc
    CONTEXTUAL_OVERRIDE = "contextual_override"  # a context document names an authority


class ConflictAction(str, Enum):
    AUTO_INGEST = "auto_ingest"                # low risk, ingest new doc, keep both
    DISCARD_DUPLICATE = "discard_duplicate"    # near-identical, skip re-ingesting
    INGEST_AND_SUPERSEDE = "ingest_and_supersede"  # ingest new, mark existing superseded
    NEEDS_REVIEW = "needs_review"              # ambiguous update, human should decide
    QUARANTINE_NEW = "quarantine_new"          # hold new doc back, existing wins
    QUARANTINE_EXISTING = "quarantine_existing"  # existing doc loses, new one wins
    AUTO_RESOLVE = "auto_resolve"              # context doc named a clear authority


@dataclass
class Document:
    id: str
    title: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    status: DocumentStatus = DocumentStatus.ACTIVE
    created_at: float = field(default_factory=now)
    updated_at: float = field(default_factory=now)

    @staticmethod
    def create(title: str, content: str, metadata: Optional[Dict[str, Any]] = None) -> "Document":
        return Document(id=new_id("doc"), title=title, content=content, metadata=metadata or {})


@dataclass
class ComparisonResult:
    """Output of an LLM (or heuristic) comparison between two documents."""
    classification: ConflictClassification
    conflict_score: float  # 0 (no conflict) - 100 (total contradiction)
    reasoning: str
    authoritative_doc_id: Optional[str] = None  # set when context names a winner


@dataclass
class ConflictRecord:
    id: str
    new_doc_id: str
    existing_doc_id: str
    similarity: float
    classification: ConflictClassification
    conflict_score: float
    reasoning: str
    action: ConflictAction
    context_doc_ids: List[str] = field(default_factory=list)
    authoritative_doc_id: Optional[str] = None
    created_at: float = field(default_factory=now)
    resolved: bool = False
    resolution_note: str = ""

    @staticmethod
    def create(**kwargs) -> "ConflictRecord":
        return ConflictRecord(id=new_id("cfl"), **kwargs)


@dataclass
class IngestResult:
    document: Document
    conflicts: List[ConflictRecord]
    final_action: str
    message: str
