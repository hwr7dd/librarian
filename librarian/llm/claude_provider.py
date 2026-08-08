"""Claude-backed reasoning provider (Anthropic API)."""
from __future__ import annotations

import json
import re
from typing import List, Optional

from librarian.core.models import ComparisonResult, ConflictClassification, Document
from librarian.llm.base import LLMProvider, build_prompt


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Could not find JSON in LLM response: {text[:200]}")
    return json.loads(match.group(0))


class ClaudeProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-5"):
        try:
            import anthropic
        except ImportError as e:
            raise ImportError("anthropic package required: pip install anthropic") from e
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for the Claude provider.")
        self._client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def compare_documents(
        self,
        new_doc: Document,
        existing_doc: Document,
        context_docs: Optional[List[Document]] = None,
    ) -> ComparisonResult:
        prompt = build_prompt(new_doc, existing_doc, context_docs)
        resp = self._client.messages.create(
            model=self.model,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in resp.content if hasattr(block, "text"))
        data = _extract_json(text)

        authoritative_doc_id = None
        if data.get("authoritative_doc_id") == "new":
            authoritative_doc_id = "new"
        elif data.get("authoritative_doc_id") == "existing":
            authoritative_doc_id = "existing"

        return ComparisonResult(
            classification=ConflictClassification(data["classification"]),
            conflict_score=float(data["conflict_score"]),
            reasoning=data.get("reasoning", ""),
            authoritative_doc_id=authoritative_doc_id,
        )
