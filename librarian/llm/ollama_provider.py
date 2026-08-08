"""Ollama-backed reasoning provider.

Runs entirely against a local Ollama server (https://ollama.com) — no API
key, no data leaving the machine. Requires `ollama serve` running locally
(or reachable at OLLAMA_HOST) and the target model already pulled, e.g.
`ollama pull llama3.1`.
"""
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


class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, host: str = "http://localhost:11434", model: str = "llama3.1"):
        try:
            import ollama
        except ImportError as e:
            raise ImportError("ollama package required: pip install ollama") from e
        self._client = ollama.Client(host=host)
        self.model = model

    def compare_documents(
        self,
        new_doc: Document,
        existing_doc: Document,
        context_docs: Optional[List[Document]] = None,
    ) -> ComparisonResult:
        prompt = build_prompt(new_doc, existing_doc, context_docs)
        try:
            resp = self._client.chat(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                format="json",
                options={"temperature": 0},
            )
        except Exception as e:
            raise RuntimeError(
                f"Could not reach Ollama at the configured host, or model '{self.model}' is not "
                f"pulled locally (try `ollama pull {self.model}`). Original error: {e}"
            ) from e

        text = resp["message"]["content"]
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
