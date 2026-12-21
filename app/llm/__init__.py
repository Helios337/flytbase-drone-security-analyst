"""OpenAI-compatible language and vision model access (OpenRouter by default)."""

from app.llm.client import LLMClient, LLMError, get_llm, parse_json_object

__all__ = ["LLMClient", "LLMError", "get_llm", "parse_json_object"]
