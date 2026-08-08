"""Decision engine: maps a classification + conflict_score to an action.

This is intentionally a pure function of (classification, score, thresholds)
so it's easy to test and to tune without touching the LLM/agent code.
"""
from __future__ import annotations

from librarian.core.config import LibrarianConfig
from librarian.core.models import ConflictAction, ConflictClassification


def decide_action(
    classification: ConflictClassification,
    conflict_score: float,
    config: LibrarianConfig,
    authoritative_doc_id: str | None = None,
) -> ConflictAction:
    if classification == ConflictClassification.CONTEXTUAL_OVERRIDE:
        return ConflictAction.AUTO_RESOLVE

    if classification == ConflictClassification.IDENTICAL:
        return ConflictAction.DISCARD_DUPLICATE

    if classification == ConflictClassification.ADDITIVE:
        return ConflictAction.AUTO_INGEST

    if classification == ConflictClassification.UPDATE:
        if conflict_score <= config.update_max_score:
            return ConflictAction.INGEST_AND_SUPERSEDE
        return ConflictAction.NEEDS_REVIEW

    if classification == ConflictClassification.CONTRADICTORY:
        return ConflictAction.NEEDS_REVIEW

    # Fallback safety net — never silently auto-ingest something unclassified.
    return ConflictAction.NEEDS_REVIEW
