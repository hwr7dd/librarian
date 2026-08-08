"""OpenAI-backed reasoning provider."""
from __future__ import annotations

import json
from typing import List, Optional

from librarian.core.models import ComparisonResult, ConflictClassification, Document
from librarian.llm.base import LLMProvider, build_prompt


class OpenAIProvider(LLMProvider):
    name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini"):
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("openai package required: pip install openai") from e
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for the OpenAI provider.")
        self._client = OpenAI(api_key=api_key)
        self.model = model

    def compare_documents(
        self,
        new_doc: Document,
        existing_doc: Document,
        context_docs: Optional[List[Document]] = None,
    ) -> ComparisonResult:
        prompt = build_prompt(new_doc, existing_doc, context_docs)
        resp = self._client.chat.completions.create(
            model=self.model,
            response_format={"type": "json_object"},
            messages=[{"role": "user", "content": prompt}],
        )
        data = json.loads(resp.choices[0].message.content)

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
