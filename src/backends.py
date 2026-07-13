"""
Unified backend client that wraps vLLM, Ollama, and OpenAI-compatible APIs
under a single interface. In CI/test mode, falls back to a mock backend.
"""
from __future__ import annotations

import asyncio
import random
import time
from abc import ABC, abstractmethod
from typing import AsyncIterator, Optional

import httpx

from src.models import BackendType

# Module-level seeded RNG — deterministic by default, overridable for tests
_rng = random.Random(42)


class InferenceBackend(ABC):
    """Abstract base for all inference backends."""

    @abstractmethod
    async def health(self) -> bool: ...

    @abstractmethod
    async def complete(self, prompt: str, max_tokens: int = 256) -> tuple[str, int]:
        """Returns (text, token_count)."""
        ...

    @abstractmethod
    async def stream(self, prompt: str, max_tokens: int = 256) -> AsyncIterator[str]:
        """Yields text chunks as they arrive."""
        ...

    @abstractmethod
    async def list_models(self) -> list[str]: ...


# ── Mock backend (for CI / demo) ──────────────────────────────────────────────

class MockBackend(InferenceBackend):
    """Simulates an LLM backend with configurable latency and failures."""

    def __init__(self, latency_ms: float = 80.0, fail_rate: float = 0.0, seed: int = 42):
        self.latency_ms = latency_ms
        self.fail_rate = fail_rate
        self._call_count = 0
        self._rng = random.Random(seed)

    async def health(self) -> bool:
        await asyncio.sleep(self.latency_ms / 1000)
        return True

    async def complete(self, prompt: str, max_tokens: int = 256) -> tuple[str, int]:
        self._call_count += 1
        await asyncio.sleep(self.latency_ms / 1000 + self._rng.uniform(0, 0.02))
        if self._rng.random() < self.fail_rate:
            raise RuntimeError("Simulated backend failure")
        tokens = max(10, min(max_tokens, len(prompt.split()) * 2))
        text = f"[Mock response #{self._call_count} for: {prompt[:40]}...]"
        return text, tokens

    async def stream(self, prompt: str, max_tokens: int = 256) -> AsyncIterator[str]:
        words = f"Streaming mock response for: {prompt[:30]}".split()
        for word in words:
            await asyncio.sleep(0.015 + self._rng.uniform(0, 0.01))
            yield word + " "

    async def list_models(self) -> list[str]:
        return ["mock-model-v1", "mock-model-v2"]


# ── OpenAI-compatible backend (works for vLLM, local OpenAI-compat servers) ──

class OpenAICompatBackend(InferenceBackend):
    """Talks to any OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(self, base_url: str, api_key: str = "none", model: str = "default"):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as c:
                r = await c.get(f"{self.base_url}/v1/models", headers=self._headers)
                return r.status_code == 200
        except Exception:
            return False

    async def complete(self, prompt: str, max_tokens: int = 256) -> tuple[str, int]:
        async with httpx.AsyncClient(timeout=60.0) as c:
            r = await c.post(
                f"{self.base_url}/v1/chat/completions",
                headers=self._headers,
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "stream": False,
                },
            )
            r.raise_for_status()
            data = r.json()
            text = data["choices"][0]["message"]["content"]
            tokens = data["usage"]["completion_tokens"]
            return text, tokens

    async def stream(self, prompt: str, max_tokens: int = 256) -> AsyncIterator[str]:
        async with httpx.AsyncClient(timeout=60.0) as c:
            async with c.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                headers=self._headers,
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": max_tokens,
                    "stream": True,
                },
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line.startswith("data: ") and "[DONE]" not in line:
                        import json
                        try:
                            chunk = json.loads(line[6:])
                            delta = chunk["choices"][0]["delta"].get("content", "")
                            if delta:
                                yield delta
                        except Exception:
                            pass

    async def list_models(self) -> list[str]:
        async with httpx.AsyncClient(timeout=10.0) as c:
            r = await c.get(f"{self.base_url}/v1/models", headers=self._headers)
            r.raise_for_status()
            return [m["id"] for m in r.json()["data"]]


# ── Ollama backend ────────────────────────────────────────────────────────────

class OllamaBackend(InferenceBackend):
    """Native Ollama API client."""

    def __init__(self, base_url: str = "http://localhost:11434", model: str = "llama3"):
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def health(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5.0) as c:
                r = await c.get(f"{self.base_url}/api/tags")
                return r.status_code == 200
        except Exception:
            return False

    async def complete(self, prompt: str, max_tokens: int = 256) -> tuple[str, int]:
        async with httpx.AsyncClient(timeout=120.0) as c:
            r = await c.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False,
                      "options": {"num_predict": max_tokens}},
            )
            r.raise_for_status()
            data = r.json()
            return data["response"], data.get("eval_count", 0)

    async def stream(self, prompt: str, max_tokens: int = 256) -> AsyncIterator[str]:
        async with httpx.AsyncClient(timeout=120.0) as c:
            async with c.stream(
                "POST", f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": True,
                      "options": {"num_predict": max_tokens}},
            ) as resp:
                import json
                async for line in resp.aiter_lines():
                    if line:
                        try:
                            chunk = json.loads(line)
                            if chunk.get("response"):
                                yield chunk["response"]
                        except Exception:
                            pass

    async def list_models(self) -> list[str]:
        async with httpx.AsyncClient(timeout=10.0) as c:
            r = await c.get(f"{self.base_url}/api/tags")
            r.raise_for_status()
            return [m["name"] for m in r.json()["models"]]


# ── Factory ───────────────────────────────────────────────────────────────────

def create_backend(backend_type: BackendType, **kwargs) -> InferenceBackend:
    if backend_type == BackendType.MOCK:
        return MockBackend(**kwargs)
    elif backend_type == BackendType.OLLAMA:
        return OllamaBackend(**kwargs)
    elif backend_type in (BackendType.VLLM, BackendType.OPENAI, BackendType.OPENAI_COMPATIBLE):
        return OpenAICompatBackend(**kwargs)
    raise ValueError(f"Unknown backend: {backend_type}")
