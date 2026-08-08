"""ConflictAgent: orchestrates similarity search results into conflict
decisions using an LLMProvider for the actual judgment call.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from librarian.agent.scoring import decide_action
from librarian.core.config import LibrarianConfig
from librarian.core.models import ConflictAction, ConflictRecord, Document
from librarian.llm.base import LLMProvider


class ConflictAgent:
    def __init__(self, llm_provider: LLMProvider, config: LibrarianConfig):
        self.llm_provider = llm_provider
        self.config = config

    def evaluate(
        self,
        new_doc: Document,
        candidates: List[Tuple[Document, float]],
        context_docs: Optional[List[Document]] = None,
    ) -> List[ConflictRecord]:
        """Compare new_doc against each (existing_doc, similarity) candidate.

        Returns one ConflictRecord per candidate, each carrying its own
        classification/score/action so the pipeline can apply per-pair
        decisions (e.g. additive vs one existing doc, contradictory vs
        another).
        """
        records: List[ConflictRecord] = []
        for existing_doc, similarity in candidates:
            result = self.llm_provider.compare_documents(new_doc, existing_doc, context_docs)
            action = decide_action(result.classification, result.conflict_score, self.config, result.authoritative_doc_id)

            authoritative_doc_id = None
            if result.authoritative_doc_id == "new":
                authoritative_doc_id = new_doc.id
            elif result.authoritative_doc_id == "existing":
                authoritative_doc_id = existing_doc.id

            records.append(
                ConflictRecord.create(
                    new_doc_id=new_doc.id,
                    existing_doc_id=existing_doc.id,
                    similarity=similarity,
                    classification=result.classification,
                    conflict_score=result.conflict_score,
                    reasoning=result.reasoning,
                    action=action,
                    context_doc_ids=[c.id for c in (context_docs or [])],
                    authoritative_doc_id=authoritative_doc_id,
                )
            )
        return records
