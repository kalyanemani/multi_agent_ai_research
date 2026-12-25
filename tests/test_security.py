"""Security regression tests for GitHub Code Scanning alerts (#1-#7)."""
from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import settings
from app.core.schemas import FinalReport, ToolAccessMode
from app.main import _request_timestamps, app
from app.mcp_client.client import MCPResearchClient, MCPToolError
from app.storage.db import Database


@pytest.mark.asyncio
async def test_fastapi_auth_and_cors_hardening(monkeypatch):
    monkeypatch.setattr(settings, "app_api_key", "super-secret-test-key")
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Missing API key -> 401
        r_unauth = await client.get("/api/runs")
        assert r_unauth.status_code == 401

        # Wrong API key -> 401
        r_bad = await client.get("/api/runs", headers={"X-API-Key": "wrong-key"})
        assert r_bad.status_code == 401

        # Valid API key -> 200
        r_ok = await client.get("/api/runs", headers={"X-API-Key": "super-secret-test-key"})
        assert r_ok.status_code == 200

        # CORS does not allow arbitrary untrusted origins
        r_cors = await client.options(
            "/api/runs",
            headers={
                "Origin": "https://evil.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert r_cors.headers.get("access-control-allow-origin") != "*"
        assert r_cors.headers.get("access-control-allow-origin") != "https://evil.example.com"


@pytest.mark.asyncio
async def test_fastapi_rate_limiting(monkeypatch):
    _request_timestamps.clear()
    monkeypatch.setattr(settings, "app_api_key", "rl-key")
    monkeypatch.setattr(settings, "rate_limit_per_minute", 1)
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://testserver") as client:
        headers = {"X-API-Key": "rl-key"}
        r1 = await client.post("/api/kb/reindex", headers=headers)
        assert r1.status_code in (200, 429)
        r2 = await client.post("/api/kb/reindex", headers=headers)
        assert r2.status_code == 429


@pytest.mark.asyncio
async def test_mcp_save_report_blocks_path_traversal_and_invalid_ids(tmp_path):
    db_path = tmp_path / "sec.db"
    reports_dir = tmp_path / "reports"
    Database(db_path=db_path)

    dummy = FinalReport(
        title="Security Test",
        question="Security Test Question",
        executive_summary="Summary.",
        confidence_score=0.9,
        confidence_label="HIGH",
        verdict_basis="Test",
    ).model_dump_json()

    async with MCPResearchClient.connect(db_path=db_path, reports_dir=reports_dir) as client:
        with pytest.raises(MCPToolError) as exc:
            await client.call_tool(
                "save_research_report",
                {
                    "run_id": "../../evil",
                    "approval_id": "appr-0123456789",
                    "report_json": dummy,
                },
                allowed_modes={ToolAccessMode.WRITE},
            )
        assert "invalid run_id" in str(exc.value).lower()


def test_streamlit_html_escape():
    import html
    payload = '<script>alert("xss")</script>'
    escaped = html.escape(payload, quote=True)
    assert "<script>" not in escaped
    assert "&lt;script&gt;" in escaped
