"""Zero-cost LLM adapter: Local Ollama -> Free Groq Tier -> Deterministic Grounded Fallback.

Every response explicitly records the exact provider and model used so UI traces and audit
logs remain fully transparent. Never uses paid APIs.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional

import httpx

from app.core.config import settings

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    text: str
    provider: str
    model: str
    is_fallback: bool = False


class LLMClient:
    """Async adapter supporting Ollama (local), Groq (free tier), and offline grounded fallback."""

    def __init__(
        self,
        *,
        ollama_model_override: Optional[str] = None,
        groq_model_override: Optional[str] = None,
        groq_api_key_override: Optional[str] = None,
    ) -> None:
        self.ollama_model_override = ollama_model_override
        self.groq_model_override = groq_model_override
        self.groq_api_key_override = groq_api_key_override

    @property
    def active_ollama_model(self) -> str:
        return (self.ollama_model_override or settings.ollama_model).strip()

    @property
    def active_groq_model(self) -> str:
        return (self.groq_model_override or settings.groq_model).strip()

    @property
    def active_groq_key(self) -> str:
        return (self.groq_api_key_override if self.groq_api_key_override is not None else settings.groq_api_key).strip()

    async def probe_status(self) -> dict[str, Any]:
        ollama_available = False
        ollama_models: list[str] = []
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                resp = await client.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
                if resp.status_code == 200:
                    data = resp.json()
                    ollama_models = sorted(
                        m.get("name", "") for m in data.get("models", []) if m.get("name")
                    )
                    ollama_available = len(ollama_models) > 0
        except Exception:
            ollama_available = False

        groq_key = self.active_groq_key
        groq_configured = bool(groq_key)
        groq_models: list[str] = []
        groq_reachable = False
        if groq_configured:
            try:
                async with httpx.AsyncClient(timeout=4.0) as client:
                    resp = await client.get(
                        "https://api.groq.com/openai/v1/models",
                        headers={"Authorization": f"Bearer {groq_key}"},
                    )
                    if resp.status_code == 200:
                        groq_reachable = True
                        skip_tokens = ("whisper", "orpheus", "guard", "tts")
                        groq_models = sorted(
                            m["id"]
                            for m in resp.json().get("data", [])
                            if m.get("id") and not any(tok in m["id"].lower() for tok in skip_tokens)
                        )
            except Exception:
                groq_reachable = False

        active_mode = settings.llm_provider.lower()
        if active_mode == "auto":
            if ollama_available:
                recommended = f"ollama:{self.active_ollama_model}"
            elif groq_configured:
                recommended = f"groq:{self.active_groq_model}"
            else:
                recommended = "offline-grounded-fallback"
        elif active_mode == "ollama":
            recommended = f"ollama:{self.active_ollama_model}" if ollama_available else "offline-grounded-fallback"
        elif active_mode == "groq":
            recommended = f"groq:{self.active_groq_model}" if groq_configured else "offline-grounded-fallback"
        else:
            recommended = "offline-grounded-fallback"

        return {
            "configured_mode": settings.llm_provider,
            "ollama_available": ollama_available,
            "ollama_base_url": settings.ollama_base_url,
            "ollama_model": self.active_ollama_model,
            "ollama_models": ollama_models,
            "groq_configured": groq_configured,
            "groq_reachable": groq_reachable,
            "groq_model": self.active_groq_model,
            "groq_models": groq_models,
            "active_provider": recommended,
        }

    async def complete_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        fallback_fn: Callable[[], str],
        provider_override: Optional[str] = None,
        temperature: float = 0.1,
    ) -> LLMResponse:
        mode = (provider_override or settings.llm_provider or "auto").lower()

        if mode in ("auto", "ollama"):
            try:
                text = await self._call_ollama(system_prompt, user_prompt, temperature=temperature)
                return LLMResponse(
                    text=text,
                    provider="ollama",
                    model=self.active_ollama_model,
                    is_fallback=False,
                )
            except Exception as exc:
                logger.info("Ollama unavailable or failed (%s); checking next free provider", exc)

        if mode in ("auto", "groq") and self.active_groq_key:
            try:
                text = await self._call_groq(system_prompt, user_prompt, temperature=temperature)
                return LLMResponse(
                    text=text,
                    provider="groq",
                    model=self.active_groq_model,
                    is_fallback=False,
                )
            except Exception as exc:
                logger.info("Groq free tier failed (%s); using deterministic grounded fallback", exc)

        return LLMResponse(
            text=fallback_fn(),
            provider="fallback",
            model="deterministic-grounded-v1",
            is_fallback=True,
        )

    async def _call_ollama(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.active_ollama_model,
            "stream": False,
            "format": "json",
            "options": {"temperature": temperature, "num_ctx": 8192},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        # Fast connect timeout so offline Ollama fails over to Groq in ~1.5s instead of 45s
        ol_timeout = httpx.Timeout(
            connect=1.5,
            read=settings.ollama_timeout_seconds,
            write=5.0,
            pool=2.0,
        )
        async with httpx.AsyncClient(timeout=ol_timeout) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            msg = data.get("message", {}).get("content", "")
            if not msg.strip():
                raise RuntimeError("Ollama returned empty content")
            return msg.strip()

    async def _call_groq(self, system_prompt: str, user_prompt: str, temperature: float) -> str:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.active_groq_key}",
            "Content-Type": "application/json",
        }
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        base_payload: dict[str, Any] = {
            "model": self.active_groq_model,
            "temperature": temperature,
            "max_completion_tokens": 4096,
            "messages": messages,
        }
        async with httpx.AsyncClient(timeout=settings.groq_timeout_seconds) as client:
            # First try strict JSON mode; if a model rejects json_object format, retry without it
            payload_json = {**base_payload, "response_format": {"type": "json_object"}}
            resp = await client.post(url, headers=headers, json=payload_json)
            if resp.status_code == 400 and "json" in resp.text.lower():
                resp = await client.post(url, headers=headers, json=base_payload)
            resp.raise_for_status()
            data = resp.json()
            msg = data["choices"][0]["message"]["content"]
            if not msg or not msg.strip():
                raise RuntimeError("Groq returned empty content")
            return msg.strip()
