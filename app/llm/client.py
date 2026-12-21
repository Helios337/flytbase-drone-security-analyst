"""Thin wrapper over an OpenAI-compatible chat API.

OpenRouter is the default endpoint, so any model it serves (Gemini, Claude,
GPT) can be selected by name without code changes. Everything that calls a
model goes through this module, which keeps retries, timeouts and JSON
parsing in one place and lets tests swap in a fake client.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import time
from typing import Any, Protocol

from app.config import Settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """The model could not be reached or returned something unusable."""


class ChatModel(Protocol):
    model: str

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> Any: ...


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object in a model reply, tolerating code fences and prose."""
    if not text:
        raise LLMError("empty model reply")
    cleaned = _FENCE.sub("", text.strip())
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start < 0 or end <= start:
            raise LLMError(f"no JSON object in reply: {text[:200]!r}") from None
        try:
            value = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as exc:
            raise LLMError(f"invalid JSON in reply: {exc}") from exc
    if not isinstance(value, dict):
        raise LLMError("model reply was JSON but not an object")
    return value


def image_part(jpeg: bytes) -> dict[str, Any]:
    encoded = base64.b64encode(jpeg).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}}


class LLMClient:
    """OpenAI-compatible client with bounded retries."""

    def __init__(self, settings: Settings) -> None:
        from openai import OpenAI

        self.settings = settings
        self.model = settings.agent_model
        self.vision_model = settings.vision_model
        self._client = OpenAI(
            api_key=settings.agent_api_key,
            base_url=settings.agent_base_url or None,
            timeout=settings.llm_timeout_s,
            max_retries=0,
            default_headers={
                # OpenRouter attribution headers; ignored by other providers.
                "HTTP-Referer": "https://github.com/Helios337/flytbase-drone-security-analyst",
                "X-Title": "Drone Security Analyst",
            },
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
    ) -> Any:
        """Return the first choice's message object."""
        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "temperature": self.settings.agent_temperature if temperature is None else temperature,
        }
        if tools:
            kwargs["tools"] = tools
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if max_tokens:
            kwargs["max_tokens"] = max_tokens

        last_error: Exception | None = None
        for attempt in range(3):
            try:
                response = self._client.chat.completions.create(**kwargs)
                if not response.choices:
                    raise LLMError("model returned no choices")
                return response.choices[0].message
            except LLMError:
                raise
            except Exception as exc:  # noqa: BLE001 - network and provider errors are retried
                last_error = exc
                logger.warning("LLM call failed (attempt %d): %s", attempt + 1, exc)
                time.sleep(1.5 * (attempt + 1))
        raise LLMError(f"model call failed after retries: {last_error}")

    def complete_json(
        self,
        system: str,
        user: str | list[dict[str, Any]],
        *,
        model: str | None = None,
        max_tokens: int | None = 12000,
    ) -> dict[str, Any]:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        message = self.chat(messages, json_mode=True, model=model, max_tokens=max_tokens)
        return parse_json_object(message.content or "")

    def describe_image(self, system: str, prompt: str, jpeg: bytes) -> dict[str, Any]:
        content = [{"type": "text", "text": prompt}, image_part(jpeg)]
        return self.complete_json(system, content, model=self.vision_model)


def get_llm(settings: Settings) -> LLMClient | None:
    """The configured client, or None when no key is set or the provider is deterministic."""
    if not settings.llm_enabled:
        return None
    return LLMClient(settings)
