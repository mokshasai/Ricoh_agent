"""Swappable LLM provider. Selected via LLM_PROVIDER env var."""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class BaseLLMProvider(ABC):
    """Interface every LLM backend must implement."""

    @abstractmethod
    async def generate(self, prompt: str, system: str = "", temperature: float = 0.1) -> str:
        ...

    async def generate_json(self, prompt: str, system: str = "", temperature: float = 0.0) -> dict[str, Any]:
        """Generate and parse JSON. Falls back to raw text extraction on parse failure."""
        raw = await self.generate(prompt, system, temperature)
        return _safe_parse_json(raw)


# ── OpenAI ────────────────────────────────────

class OpenAIProvider(BaseLLMProvider):
    def __init__(self, api_key: str, model: str):
        from openai import AsyncOpenAI
        self.client = AsyncOpenAI(api_key=api_key)
        self.model = model

    async def generate(self, prompt: str, system: str = "", temperature: float = 0.1) -> str:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=4096,
        )
        return resp.choices[0].message.content or ""


# ── Gemini ────────────────────────────────────

class GeminiProvider(BaseLLMProvider):
    def __init__(self, api_key: str, model: str):
        from google import genai
        self.client = genai.Client(api_key=api_key)
        self.model = model

    async def generate(self, prompt: str, system: str = "", temperature: float = 0.1) -> str:
        import asyncio
        from google.genai import types
        full_prompt = f"{system}\n\n{prompt}" if system else prompt

        # Run sync Gemini call in executor to avoid blocking the event loop
        def _call() -> str:
            response = self.client.models.generate_content(
                model=self.model,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature,
                    max_output_tokens=4096,
                ),
            )
            return response.text or ""

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, _call)


# ── Ollama ────────────────────────────────────

class OllamaProvider(BaseLLMProvider):
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def generate(self, prompt: str, system: str = "", temperature: float = 0.1) -> str:
        import httpx
        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {"temperature": temperature},
        }
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            return resp.json().get("response", "")


# ── Factory ───────────────────────────────────

def get_llm_provider() -> BaseLLMProvider:
    from config import settings
    match settings.llm_provider:
        case "openai":
            if not settings.openai_api_key:
                raise ValueError("OPENAI_API_KEY not set")
            return OpenAIProvider(settings.openai_api_key, settings.openai_model)
        case "gemini":
            if not settings.gemini_api_key:
                raise ValueError("GEMINI_API_KEY not set")
            return GeminiProvider(settings.gemini_api_key, settings.gemini_model)
        case "ollama":
            return OllamaProvider(settings.ollama_base_url, settings.ollama_model)
        case _:
            raise ValueError(f"Unknown LLM provider: {settings.llm_provider}")


# ── Safe JSON Parser ──────────────────────────

def _safe_parse_json(raw: str) -> dict[str, Any]:
    """Try multiple strategies to extract JSON from an LLM response."""
    raw = raw.strip()
    # Strategy 1: direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Strategy 2: extract from markdown fences
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1).strip())
        except json.JSONDecodeError:
            pass
    # Strategy 3: find first { ... } block
    brace_match = re.search(r"\{.*\}", raw, re.DOTALL)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass
    # Hard fallback
    logger.warning("JSON parse failed on LLM output. Returning raw text wrapper.")
    return {"raw_text": raw, "_parse_failed": True}
