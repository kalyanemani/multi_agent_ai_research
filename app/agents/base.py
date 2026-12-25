"""Shared agent execution helper with strict Pydantic validation, JSON extraction, and repair retries."""
from __future__ import annotations

import json
import re
import time
from typing import Any, Callable, Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from app.core.config import settings
from app.llm.client import LLMClient
from app.storage.db import Database

T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """Raised when an agent fails to return schema-valid JSON after repair retries."""


def extract_json_object(raw_text: str) -> str:
    """Strip markdown fences or surrounding prose and extract the outermost JSON object."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    if text.startswith("{") and text.endswith("}"):
        return text
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


async def run_structured_agent(
    *,
    agent_name: str,
    run_id: str,
    db: Database,
    llm: LLMClient,
    system_prompt: str,
    user_prompt: str,
    output_schema: Type[T],
    fallback_fn: Callable[[], str],
    provider_override: Optional[str] = None,
    inject_malformed_once: bool = False,
    unrecoverable_malformed: bool = False,
    max_retries: Optional[int] = None,
) -> tuple[T, str]:
    """Invoke an agent, validate structured output with Pydantic, and retry with repair prompt on failure."""
    retries = settings.llm_max_retries if max_retries is None else max_retries
    current_prompt = user_prompt
    last_error = ""

    for attempt in range(1, retries + 2):
        t0 = time.perf_counter()
        if unrecoverable_malformed:
            raw_text = "<<<CORRUPT_NON_JSON_STREAM: {broken: [1,2>>>"
            provider_label = "fault-injection:corrupt"
            is_fallback = False
        elif inject_malformed_once and attempt == 1:
            raw_text = "SORRY I FORGOT JSON! Here is unstructured prose with {broken_key: missing_quotes"
            provider_label = "fault-injection:malformed-once"
            is_fallback = False
        else:
            resp = await llm.complete_json(
                system_prompt=system_prompt,
                user_prompt=current_prompt,
                fallback_fn=fallback_fn,
                provider_override=provider_override,
            )
            raw_text = resp.text
            provider_label = f"{resp.provider}:{resp.model}"
            is_fallback = resp.is_fallback

        latency_ms = int((time.perf_counter() - t0) * 1000)
        db.add_elapsed_ms(run_id, latency_ms)

        try:
            json_str = extract_json_object(raw_text)
            payload = json.loads(json_str)
            validated = output_schema.model_validate(payload)
            db.record_llm_provider(run_id, provider_label)
            if attempt > 1:
                db.add_trace(
                    run_id,
                    event_type="output_recovered",
                    actor=agent_name,
                    level="warning",
                    message=f"Recovered valid {output_schema.__name__} on retry attempt {attempt} (provider={provider_label})",
                    payload={"attempt": attempt, "latency_ms": latency_ms, "provider": provider_label},
                )
            else:
                db.add_trace(
                    run_id,
                    event_type="agent_output",
                    actor=agent_name,
                    level="info",
                    message=f"Produced schema-valid {output_schema.__name__} ({latency_ms} ms, provider={provider_label})",
                    payload={"attempt": attempt, "latency_ms": latency_ms, "provider": provider_label, "is_fallback": is_fallback},
                )
            return validated, provider_label
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = str(exc)
            db.add_trace(
                run_id,
                event_type="output_validation_error",
                actor=agent_name,
                level="error",
                message=f"Malformed {output_schema.__name__} on attempt {attempt}/{retries + 1}: {last_error[:260]}",
                payload={"attempt": attempt, "raw_preview": raw_text[:300], "error": last_error[:500]},
            )
            if attempt > retries:
                break
            # Build explicit schema repair prompt for next attempt
            schema_hint = json.dumps(output_schema.model_json_schema(), indent=None)[:2200]
            current_prompt = (
                f"{user_prompt}\n\n"
                f"CRITICAL REPAIR INSTRUCTION (Attempt {attempt + 1}): Your previous response failed "
                f"JSON/schema validation with error:\n{last_error[:600]}\n\n"
                f"Previous invalid output snippet:\n{raw_text[:350]}\n\n"
                f"Respond ONLY with a single valid JSON object conforming strictly to this schema:\n{schema_hint}"
            )

    raise StructuredOutputError(
        f"{agent_name} failed to produce valid {output_schema.__name__} after {retries + 1} attempts: {last_error}"
    )
