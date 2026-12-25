"""Tests genuine MCP stdio server/client handshake, dynamic discovery, RBAC, and publish auth-guard."""
from __future__ import annotations

import json
import pytest

from app.core.schemas import FinalReport, ToolAccessMode
from app.mcp_client.client import MCPResearchClient, MCPToolError
from app.storage.db import Database


@pytest.mark.asyncio
async def test_mcp_discovery_and_read_tools(tmp_path):
    db_path = tmp_path / "test.db"
    reports_dir = tmp_path / "reports"
    Database(db_path=db_path)

    async with MCPResearchClient.connect(db_path=db_path, reports_dir=reports_dir) as client:
        tools = client.list_discovered_tools()
        names = {t["name"] for t in tools}
        assert {
            "list_knowledge_base_documents",
            "search_knowledge_base",
            "get_document_section",
            "get_approval_status",
            "request_human_approval",
            "save_research_report",
        }.issubset(names)

        # Read-only KB listing
        kb_info = await client.call_tool(
            "list_knowledge_base_documents", {}, allowed_modes={ToolAccessMode.READ}
        )
        assert kb_info["document_count"] >= 5
        assert kb_info["total_pages"] >= 20

        # Search via MCP
        search_res = await client.call_tool(
            "search_knowledge_base",
            {"query": "hybrid retrieval BM25 RRF reranking", "top_k": 3},
            allowed_modes={ToolAccessMode.READ},
        )
        assert search_res["total_hits"] >= 1
        top = search_res["hits"][0]

        # Read full section via MCP
        sec = await client.call_tool(
            "get_document_section",
            {"doc_id": top["doc_id"], "section_id": top["section_id"]},
            allowed_modes={ToolAccessMode.READ},
        )
        assert len(sec["content"]) > 100


@pytest.mark.asyncio
async def test_mcp_read_write_separation_and_publish_guard(tmp_path):
    db_path = tmp_path / "guard.db"
    reports_dir = tmp_path / "reports"
    db = Database(db_path=db_path)
    run = db.create_run(
        question="Test approval guard",
        confidence_threshold=0.72,
        max_revisions=2,
        fault_injection={},
    )

    dummy_report = FinalReport(
        title="Test Report",
        question="Test approval guard",
        executive_summary="Summary text.",
        confidence_score=0.85,
        confidence_label="HIGH",
        verdict_basis="Unit test",
    ).model_dump_json()

    async with MCPResearchClient.connect(db_path=db_path, reports_dir=reports_dir) as client:
        # 1. Client-side RBAC blocks read-only agent from invoking WRITE tool
        with pytest.raises(MCPToolError) as exc_info:
            await client.call_tool(
                "save_research_report",
                {"run_id": run["run_id"], "approval_id": "fake", "report_json": dummy_report},
                allowed_modes={ToolAccessMode.READ},
            )
        assert exc_info.value.error_type == "permission_denied"

        # 2. Server-side hard guard blocks bogus approval_id even when WRITE is permitted
        with pytest.raises(MCPToolError) as exc_info2:
            await client.call_tool(
                "save_research_report",
                {"run_id": run["run_id"], "approval_id": "nonexistent-id", "report_json": dummy_report},
                allowed_modes={ToolAccessMode.WRITE},
            )
        assert "publish blocked" in str(exc_info2.value).lower()

        # 3. Server-side hard guard blocks PENDING approval
        appr = await client.call_tool(
            "request_human_approval",
            {
                "run_id": run["run_id"],
                "gate_type": "PUBLISH_REPORT",
                "reason": "Need human approval",
                "summary": "Unit test gate",
                "evidence_snapshot_json": json.dumps({}),
            },
            allowed_modes={ToolAccessMode.WRITE},
        )
        with pytest.raises(MCPToolError) as exc_info3:
            await client.call_tool(
                "save_research_report",
                {"run_id": run["run_id"], "approval_id": appr["approval_id"], "report_json": dummy_report},
                allowed_modes={ToolAccessMode.WRITE},
            )
        assert "pending" in str(exc_info3.value).lower()

        # 4. Once APPROVED in SQLite, save_research_report succeeds!
        db.decide_approval(appr["approval_id"], "APPROVED", "Looks solid")
        receipt = await client.call_tool(
            "save_research_report",
            {"run_id": run["run_id"], "approval_id": appr["approval_id"], "report_json": dummy_report},
            allowed_modes={ToolAccessMode.WRITE},
        )
        assert receipt["saved"] is True
        assert (reports_dir / f"{run['run_id']}.md").exists()
        assert (reports_dir / f"{run['run_id']}.json").exists()
