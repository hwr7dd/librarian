from __future__ import annotations

from librarian.core.config import LibrarianConfig
from librarian.llm.base import LLMProvider


def get_llm_provider(config: LibrarianConfig) -> LLMProvider:
    provider = config.resolved_llm_provider()
    if provider == "mock":
        from librarian.llm.mock_provider import MockHeuristicProvider
        return MockHeuristicProvider()
    if provider == "anthropic":
        from librarian.llm.claude_provider import ClaudeProvider
        return ClaudeProvider(api_key=config.anthropic_api_key, model=config.anthropic_model)
    if provider == "openai":
        from librarian.llm.openai_provider import OpenAIProvider
        return OpenAIProvider(api_key=config.openai_api_key, model=config.openai_model)
    if provider == "ollama":
        from librarian.llm.ollama_provider import OllamaProvider
        return OllamaProvider(host=config.ollama_host, model=config.ollama_model)
    raise ValueError(f"Unknown LLM provider: {provider}")
