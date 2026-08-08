"""LLM reasoning provider interface.

A provider's job: given a NEW document, an EXISTING document it overlaps
with, and any CONTEXT documents (e.g. changelogs, decision records) the
caller supplied, decide how the two relate and how conflicting they are.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from librarian.core.models import ComparisonResult, Document


class LLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def compare_documents(
        self,
        new_doc: Document,
        existing_doc: Document,
        context_docs: Optional[List[Document]] = None,
    ) -> ComparisonResult:
        ...


COMPARISON_PROMPT_TEMPLATE = """You are Librarian, an agent that audits documents being submitted into a \
RAG (retrieval-augmented generation) knowledge base for conflicts with what is already indexed.

You will compare a NEW document against an EXISTING document that a vector search flagged as semantically \
similar. Decide how they relate.

Classify the relationship as exactly one of:
- "identical": near-duplicate, no meaningful new information.
- "additive": the new document adds information without changing or removing any fact stated in the existing document.
- "update": the new document changes, corrects, removes, or supersedes some facts in the existing document, but they mostly agree.
- "contradictory": the new document directly conflicts with the existing document on one or more material facts.

Then assign a conflict_score from 0 to 100:
- 0-10: identical / no conflict
- 11-25: additive, safe to keep both
- 26-70: update, meaningfully changes prior facts
- 71-100: contradictory, cannot both be true/current at once

If CONTEXT documents are provided, check whether any of them explicitly states which of the two documents \
(new or existing) is correct, current, or authoritative (e.g. a changelog, decision record, or note saying \
"X supersedes Y" or "Y is deprecated"). If so, classify as "contextual_override" instead, and set \
authoritative_doc_id to either "new" or "existing" accordingly. If no such signal exists, leave \
authoritative_doc_id null.

Respond with ONLY a JSON object, no other text, in this exact shape:
{{"classification": "...", "conflict_score": <number>, "reasoning": "<2-4 sentences>", "authoritative_doc_id": "new" | "existing" | null}}

NEW DOCUMENT (title: {new_title}):
{new_content}

EXISTING DOCUMENT (title: {existing_title}):
{existing_content}

CONTEXT DOCUMENTS:
{context_block}
"""


def build_prompt(new_doc: Document, existing_doc: Document, context_docs: Optional[List[Document]]) -> str:
    if context_docs:
        context_block = "\n\n".join(f"[{c.title}]\n{c.content}" for c in context_docs)
    else:
        context_block = "(none provided)"
    return COMPARISON_PROMPT_TEMPLATE.format(
        new_title=new_doc.title, new_content=new_doc.content,
        existing_title=existing_doc.title, existing_content=existing_doc.content,
        context_block=context_block,
    )
