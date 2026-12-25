"""Genuine MCP stdio Client with dynamic tool discovery, schema validation, timeouts, and retries."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Optional, Type, TypeVar

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ValidationError

from app.core.config import BASE_DIR, settings
from app.core.schemas import (
    ApprovalRequestReceipt,
    ApprovalStatusResult,
    KBDocumentListResult,
    KBSearchResult,
    KBSectionResult,
    SaveReportReceipt,
    ToolAccessMode,
)

T = TypeVar("T", bound=BaseModel)

# Explicit read/write separation enforced on the client side as well as server side
TOOL_ACCESS_REGISTRY: dict[str, ToolAccessMode] = {
    "list_knowledge_base_documents": ToolAccessMode.READ,
    "search_knowledge_base": ToolAccessMode.READ,
    "get_document_section": ToolAccessMode.READ,
    "get_approval_status": ToolAccessMode.READ,
    "request_human_approval": ToolAccessMode.WRITE,
    "save_research_report": ToolAccessMode.WRITE,
}

TOOL_OUTPUT_SCHEMAS: dict[str, Type[BaseModel]] = {
    "list_knowledge_base_documents": KBDocumentListResult,
    "search_knowledge_base": KBSearchResult,
    "get_document_section": KBSectionResult,
    "get_approval_status": ApprovalStatusResult,
    "request_human_approval": ApprovalRequestReceipt,
    "save_research_report": SaveReportReceipt,
}


class MCPToolError(RuntimeError):
    """Raised when an MCP tool call fails permanently or exhausts retries."""

    def __init__(self, tool_name: str, message: str, error_type: str = "tool_error", retryable: bool = False):
        super().__init__(f"MCP tool '{tool_name}' failed ({error_type}): {message}")
        self.tool_name = tool_name
        self.error_type = error_type
        self.retryable = retryable


class DiscoveredTool(BaseModel):
    name: str
    description: str
    access_mode: ToolAccessMode
    input_schema: dict[str, Any]


def _default_server_params(
    db_path: Optional[Path] = None,
    reports_dir: Optional[Path] = None,
) -> StdioServerParameters:
    server_script = str(BASE_DIR / "mcp_server" / "server.py")
    env = dict(os.environ)
    env["MCP_DB_PATH"] = str(db_path or settings.db_file)
    env["MCP_KB_PDF_DIR"] = str(settings.pdf_dir)
    env["MCP_KB_INDEX_PATH"] = str(settings.index_file)
    env["MCP_CHROMA_DIR"] = str(settings.chroma_dir)
    env["MCP_OLLAMA_BASE_URL"] = str(settings.ollama_base_url)
    env["MCP_OLLAMA_EMBED_MODEL"] = str(settings.ollama_embed_model)
    env["MCP_REPORTS_DIR"] = str(reports_dir or settings.reports_dir)
    env["PYTHONUNBUFFERED"] = "1"
    return StdioServerParameters(
        command=sys.executable,
        args=[server_script],
        env=env,
    )


class MCPResearchClient:
    """Wraps a live MCP ClientSession connected over stdio to mcp_server/server.py."""

    def __init__(self, session: ClientSession, discovered: dict[str, DiscoveredTool]):
        self.session = session
        self.discovered_tools = discovered

    @classmethod
    @asynccontextmanager
    async def connect(
        cls,
        db_path: Optional[Path] = None,
        reports_dir: Optional[Path] = None,
    ) -> AsyncIterator["MCPResearchClient"]:
        params = _default_server_params(db_path=db_path, reports_dir=reports_dir)
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                tools_resp = await session.list_tools()
                discovered: dict[str, DiscoveredTool] = {}
                for t in tools_resp.tools:
                    mode = TOOL_ACCESS_REGISTRY.get(t.name, ToolAccessMode.WRITE)
                    discovered[t.name] = DiscoveredTool(
                        name=t.name,
                        description=t.description or "",
                        access_mode=mode,
                        input_schema=dict(t.inputSchema or {}),
                    )
                yield cls(session=session, discovered=discovered)

    def list_discovered_tools(self) -> list[dict[str, Any]]:
        return [t.model_dump() for t in self.discovered_tools.values()]

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        allowed_modes: Optional[set[ToolAccessMode]] = None,
        timeout_seconds: Optional[float] = None,
        max_retries: Optional[int] = None,
        on_attempt: Optional[Any] = None,
        transient_arg_overrides_on_retry: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Invoke a discovered MCP tool with permission checks, timeout, schema validation, and backoff retry."""
        if tool_name not in self.discovered_tools:
            raise MCPToolError(tool_name, "Tool not discovered on MCP server", error_type="unknown_tool")

        tool_meta = self.discovered_tools[tool_name]
        if allowed_modes is not None and tool_meta.access_mode not in allowed_modes:
            raise MCPToolError(
                tool_name,
                f"Permission denied: tool access_mode={tool_meta.access_mode.value} not in {[m.value for m in allowed_modes]}",
                error_type="permission_denied",
                retryable=False,
            )

        timeout = timeout_seconds if timeout_seconds is not None else settings.tool_timeout_seconds
        retries = max_retries if max_retries is not None else settings.tool_max_retries
        # Never blindly retry write operations that could duplicate side effects
        if tool_meta.access_mode == ToolAccessMode.WRITE:
            retries = 0

        last_err: Optional[MCPToolError] = None
        current_args = dict(arguments)

        for attempt in range(1, retries + 2):
            t0 = time.perf_counter()
            try:
                result = await asyncio.wait_for(
                    self.session.call_tool(tool_name, arguments=current_args),
                    timeout=timeout,
                )
                latency_ms = int((time.perf_counter() - t0) * 1000)

                if getattr(result, "isError", False):
                    err_text = self._extract_text(result)
                    non_retryable = any(
                        tok in err_text.lower()
                        for tok in ["publish blocked", "permission", "invalid", "not found", "unknown run_id"]
                    )
                    err = MCPToolError(
                        tool_name,
                        err_text,
                        error_type="server_error",
                        retryable=not non_retryable,
                    )
                    if on_attempt:
                        on_attempt(tool_name, tool_meta.access_mode.value, current_args, "error", attempt, latency_ms, None, str(err))
                    last_err = err
                    if non_retryable or attempt > retries:
                        raise err
                else:
                    raw_text = self._extract_text(result)
                    try:
                        parsed = json.loads(raw_text)
                    except json.JSONDecodeError as exc:
                        err = MCPToolError(
                            tool_name,
                            f"Malformed JSON payload returned by MCP server: {exc} | preview={raw_text[:120]}",
                            error_type="malformed_response",
                            retryable=True,
                        )
                        if on_attempt:
                            on_attempt(tool_name, tool_meta.access_mode.value, current_args, "malformed", attempt, latency_ms, raw_text[:400], str(err))
                        last_err = err
                        if attempt > retries:
                            raise err
                    else:
                        schema = TOOL_OUTPUT_SCHEMAS.get(tool_name)
                        if schema is not None:
                            try:
                                parsed = schema.model_validate(parsed).model_dump()
                            except ValidationError as exc:
                                err = MCPToolError(
                                    tool_name,
                                    f"Output failed Pydantic schema {schema.__name__}: {exc}",
                                    error_type="schema_validation",
                                    retryable=True,
                                )
                                if on_attempt:
                                    on_attempt(tool_name, tool_meta.access_mode.value, current_args, "schema_error", attempt, latency_ms, raw_text[:400], str(err))
                                last_err = err
                                if attempt > retries:
                                    raise err
                                await self._backoff(attempt)
                                if transient_arg_overrides_on_retry:
                                    current_args.update(transient_arg_overrides_on_retry)
                                continue

                        if on_attempt:
                            on_attempt(tool_name, tool_meta.access_mode.value, current_args, "ok", attempt, latency_ms, raw_text[:1200], None)
                        return parsed

            except asyncio.TimeoutError:
                latency_ms = int((time.perf_counter() - t0) * 1000)
                err = MCPToolError(
                    tool_name,
                    f"Timed out after {timeout:.1f}s waiting for MCP server response",
                    error_type="timeout",
                    retryable=True,
                )
                if on_attempt:
                    on_attempt(tool_name, tool_meta.access_mode.value, current_args, "timeout", attempt, latency_ms, None, str(err))
                last_err = err
                if attempt > retries:
                    raise err
            except MCPToolError:
                if last_err and not last_err.retryable:
                    raise
                if attempt > retries:
                    raise
            except Exception as exc:
                latency_ms = int((time.perf_counter() - t0) * 1000)
                err = MCPToolError(tool_name, str(exc), error_type="transport_error", retryable=True)
                if on_attempt:
                    on_attempt(tool_name, tool_meta.access_mode.value, current_args, "error", attempt, latency_ms, None, str(err))
                last_err = err
                if attempt > retries:
                    raise err

            await self._backoff(attempt)
            if transient_arg_overrides_on_retry:
                current_args.update(transient_arg_overrides_on_retry)

        assert last_err is not None
        raise last_err

    @staticmethod
    def _extract_text(result: Any) -> str:
        content = getattr(result, "content", None) or []
        parts = []
        for item in content:
            text = getattr(item, "text", None)
            if text is not None:
                parts.append(text)
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()

    @staticmethod
    async def _backoff(attempt: int) -> None:
        delay = min(1.5, 0.25 * (2 ** (attempt - 1)))
        await asyncio.sleep(delay)
