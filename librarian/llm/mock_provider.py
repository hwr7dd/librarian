"""Heuristic fallback provider — no API key required.

Runs entirely locally using text-diffing heuristics so the whole framework
is demoable out of the box. Swap in ClaudeProvider or OpenAIProvider for
real semantic reasoning (see llm/claude_provider.py, llm/openai_provider.py).

Heuristic approach:
1. Extract "field: value" / "key = value" style lines (common in specs,
   ERDs, config docs) from both documents.
2. Fields only in the new doc -> additive signal.
3. Fields in both docs with differing values -> update/contradiction signal,
   scaled by how many shared fields disagree.
4. Whole-document token overlap as a fallback for prose without fields.
5. Context documents are scanned, clause by clause, for an authority
   signal that names one of the two specific documents being compared:
     - relational verbs ("X supersedes Y", "X replaces Y") require BOTH
       titles to appear in the same clause; whichever title appears
       before the verb is treated as the winner.
     - self-referential patterns ("Y is deprecated", "Y is outdated",
       "X is the current version") require only the referenced title to
       appear in the clause, and directly mark that document as winner
       or loser.
   Requiring a specific title match (not just proximity) keeps this from
   firing on unrelated documents just because the new document's own
   title happens to appear somewhere else in the context text.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

from librarian.core.models import ComparisonResult, ConflictClassification, Document
from librarian.llm.base import LLMProvider

_FIELD_LINE = re.compile(r"^\s*[-*]?\s*([A-Za-z0-9_ /]{2,40}?)\s*[:=]\s*(.+?)\s*$")

# Relational: "<title A> <verb> <title B>" -> A wins, B loses. Requires both
# titles present in the same clause; direction is resolved by word order.
_RELATIONAL_WINNER_VERBS = [
    r"supersed(?:es|ed|ing)",
    r"replac(?:es|ed|ing)",
]

# Self-referential: describes the *mentioned* document itself as outdated.
_SELF_LOSER_PATTERNS = [
    r"is (?:now )?superseded",
    r"is (?:now )?replaced",
    r"deprecat(?:es|ed|ing)",
    r"outdated",
    r"no longer (?:valid|accurate|correct)",
]

# Self-referential: describes the *mentioned* document itself as current.
_SELF_WINNER_PATTERNS = [
    r"is (?:the )?(?:correct|current|authoritative|canonical)",
]


def _extract_fields(text: str) -> Dict[str, str]:
    fields = {}
    for line in text.splitlines():
        m = _FIELD_LINE.match(line)
        if m:
            key = m.group(1).strip().lower()
            val = m.group(2).strip().lower()
            if key and val:
                fields[key] = val
    return fields


def _token_set(text: str) -> set:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class MockHeuristicProvider(LLMProvider):
    name = "mock"

    def compare_documents(
        self,
        new_doc: Document,
        existing_doc: Document,
        context_docs: Optional[List[Document]] = None,
    ) -> ComparisonResult:
        authority = self._check_context_authority(new_doc, existing_doc, context_docs or [])
        if authority is not None:
            winner, reason = authority
            return ComparisonResult(
                classification=ConflictClassification.CONTEXTUAL_OVERRIDE,
                conflict_score=85.0,
                reasoning=reason,
                authoritative_doc_id=winner,
            )

        new_fields = _extract_fields(new_doc.content)
        existing_fields = _extract_fields(existing_doc.content)

        shared_keys = set(new_fields) & set(existing_fields)
        differing = [k for k in shared_keys if new_fields[k] != existing_fields[k]]
        added_keys = set(new_fields) - set(existing_fields)

        if shared_keys or added_keys:
            disagreement_ratio = (len(differing) / len(shared_keys)) if shared_keys else 0.0
            if not differing and added_keys:
                return ComparisonResult(
                    classification=ConflictClassification.ADDITIVE,
                    conflict_score=round(5 + min(added_keys.__len__(), 10) * 1.5, 1),
                    reasoning=(
                        f"New document adds {len(added_keys)} field(s) not present in the existing "
                        f"document ({', '.join(list(added_keys)[:5])}) and does not change any shared field."
                    ),
                )
            if disagreement_ratio >= 0.5:
                return ComparisonResult(
                    classification=ConflictClassification.CONTRADICTORY,
                    conflict_score=round(70 + min(disagreement_ratio, 1.0) * 30, 1),
                    reasoning=(
                        f"{len(differing)} of {len(shared_keys)} shared field(s) disagree between the two "
                        f"documents ({', '.join(differing[:5])}), a majority conflict on overlapping facts."
                    ),
                )
            if differing:
                return ComparisonResult(
                    classification=ConflictClassification.UPDATE,
                    conflict_score=round(26 + disagreement_ratio * 44, 1),
                    reasoning=(
                        f"{len(differing)} of {len(shared_keys)} shared field(s) differ "
                        f"({', '.join(differing[:5])}); the new document appears to update prior values."
                    ),
                )

        # No structured fields detected — fall back to token overlap on prose.
        new_tokens, existing_tokens = _token_set(new_doc.content), _token_set(existing_doc.content)
        if not new_tokens or not existing_tokens:
            jaccard = 0.0
        else:
            jaccard = len(new_tokens & existing_tokens) / len(new_tokens | existing_tokens)

        if jaccard > 0.9:
            return ComparisonResult(
                classification=ConflictClassification.IDENTICAL,
                conflict_score=round((1 - jaccard) * 20, 1),
                reasoning=f"Documents are {jaccard:.0%} similar by token overlap; treated as near-duplicates.",
            )
        new_only = new_tokens - existing_tokens
        if len(new_only) / max(len(new_tokens), 1) > 0.6:
            return ComparisonResult(
                classification=ConflictClassification.ADDITIVE,
                conflict_score=round(10 + (1 - jaccard) * 15, 1),
                reasoning="Most of the new document's content is not present in the existing document; "
                          "no structured fields conflicted, so this looks additive.",
            )
        return ComparisonResult(
            classification=ConflictClassification.UPDATE,
            conflict_score=round(30 + (1 - jaccard) * 30, 1),
            reasoning="Documents share substantial unstructured content but diverge enough that this is "
                      "flagged as a possible update; no explicit field-level contradiction was detected. "
                      "Recommend human review or a real LLM provider for higher-confidence prose comparison.",
        )

    def _check_context_authority(self, new_doc, existing_doc, context_docs):
        new_title, existing_title = new_doc.title.lower(), existing_doc.title.lower()

        for ctx in context_docs:
            for clause in re.split(r"[.;\n]", ctx.content.lower()):
                new_hit = new_title in clause
                existing_hit = existing_title in clause
                if not (new_hit or existing_hit):
                    continue

                # Relational verbs need BOTH titles in the clause; direction
                # is resolved by which title appears first.
                if new_hit and existing_hit:
                    for pattern in _RELATIONAL_WINNER_VERBS:
                        m = re.search(pattern, clause)
                        if not m:
                            continue
                        new_pos, existing_pos = clause.find(new_title), clause.find(existing_title)
                        winner = "new" if new_pos < existing_pos else "existing"
                        loser_title = existing_doc.title if winner == "new" else new_doc.title
                        winner_title = new_doc.title if winner == "new" else existing_doc.title
                        return winner, (
                            f'Context document "{ctx.title}" states "{winner_title}" {m.group(0)} '
                            f'"{loser_title}", naming {winner_title!r} as authoritative.'
                        )

                # Self-referential patterns only need the one title present.
                for pattern in _SELF_LOSER_PATTERNS:
                    if re.search(pattern, clause):
                        if existing_hit:
                            return "new", (
                                f'Context document "{ctx.title}" describes "{existing_doc.title}" as '
                                f'outdated/superseded ("{pattern}"), so the new submission wins.'
                            )
                        if new_hit:
                            return "existing", (
                                f'Context document "{ctx.title}" describes "{new_doc.title}" (the new '
                                f'submission) as outdated/superseded ("{pattern}"), so the existing '
                                f'document wins.'
                            )
                for pattern in _SELF_WINNER_PATTERNS:
                    if re.search(pattern, clause):
                        if existing_hit:
                            return "existing", (
                                f'Context document "{ctx.title}" describes "{existing_doc.title}" as '
                                f'current/authoritative ("{pattern}"), so the new submission is quarantined.'
                            )
                        if new_hit:
                            return "new", (
                                f'Context document "{ctx.title}" describes "{new_doc.title}" (the new '
                                f'submission) as current/authoritative ("{pattern}"), so the existing '
                                f'document is superseded.'
                            )
        return None
