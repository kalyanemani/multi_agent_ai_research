"""End-to-end tests covering all 5 required A7 scenarios + simulated server restart persistence."""
from __future__ import annotations

import pytest

from app.core.schemas import ApprovalGateType, WorkflowState
from app.orchestrator.engine import OrchestratorEngine
from app.storage.db import Database


def _new_engine(tmp_path, db_name="orch.db"):
    db_path = tmp_path / db_name
    reports_dir = tmp_path / "reports"
    db = Database(db_path=db_path)
    return db, OrchestratorEngine(db=db, reports_dir=reports_dir)


@pytest.mark.asyncio
async def test_scenario_1_normal_request_and_restart_publish(tmp_path):
    db, engine = _new_engine(tmp_path)
    run = db.create_run(
        question="Compare hybrid retrieval strategies and evaluation metrics for production RAG systems, citing evidence on reranking and faithfulness.",
        confidence_threshold=0.72,
        max_revisions=2,
        fault_injection={},
        llm_provider_override="fallback",
    )

    # First pass drafts report and pauses at MANDATORY PUBLISH_REPORT gate
    snap = await engine.execute(run["run_id"], start_from=WorkflowState.PLANNING)
    assert snap["state"] == WorkflowState.AWAITING_APPROVAL.value
    assert snap["critic"]["verdict"] == "PASS"
    assert snap["report"] is not None
    assert len(snap["reports"]) == 0  # NOT published yet!

    pending = [a for a in snap["approvals"] if a["status"] == "PENDING"][0]
    assert pending["gate_type"] == ApprovalGateType.PUBLISH_REPORT.value

    # Simulate application restart by instantiating fresh Database + OrchestratorEngine
    restarted_db = Database(db_path=db.db_path)
    restarted_engine = OrchestratorEngine(db=restarted_db, reports_dir=tmp_path / "reports")

    final_snap = await restarted_engine.submit_human_decision(
        run_id=run["run_id"],
        approval_id=pending["approval_id"],
        decision="APPROVED",
        reviewer_comment="Verified citations; approved for publication.",
        wait=True,
    )
    assert final_snap["state"] == WorkflowState.COMPLETED.value
    assert len(final_snap["reports"]) == 1
    assert final_snap["agent_calls"] >= 4
    assert final_snap["tool_calls"] >= 4


@pytest.mark.asyncio
async def test_scenario_2_conflicting_evidence_triggers_hitl(tmp_path):
    db, engine = _new_engine(tmp_path)
    run = db.create_run(
        question="Do long-context frontier LLMs outperform chunked RAG pipelines for multi-document enterprise QA?",
        confidence_threshold=0.72,
        max_revisions=2,
        fault_injection={},
        llm_provider_override="fallback",
    )

    snap = await engine.execute(run["run_id"], start_from=WorkflowState.PLANNING)
    assert snap["state"] == WorkflowState.AWAITING_APPROVAL.value
    assert snap["critic"]["verdict"] == "CONFLICT_ESCALATE"
    assert len(snap["critic"]["contradictions_found"]) >= 1

    pending = [a for a in snap["approvals"] if a["status"] == "PENDING"][0]
    assert pending["gate_type"] == ApprovalGateType.CONFLICT_EVIDENCE.value

    # Reviewer rejects conflicting conclusion -> clean REJECTED terminal state
    rej = await engine.submit_human_decision(
        run_id=run["run_id"],
        approval_id=pending["approval_id"],
        decision="REJECTED",
        reviewer_comment="Need head-to-head controlled benchmark before publishing.",
        wait=True,
    )
    assert rej["state"] == WorkflowState.REJECTED.value
    assert len(rej["reports"]) == 0


@pytest.mark.asyncio
async def test_scenario_3_unsupported_request_safe_refusal(tmp_path):
    db, engine = _new_engine(tmp_path)
    run = db.create_run(
        question="What were the exact Q4 2025 stock prices and merger terms of QuantumFlux Dynamics Inc.?",
        confidence_threshold=0.72,
        max_revisions=2,
        fault_injection={},
        llm_provider_override="fallback",
    )

    snap = await engine.execute(run["run_id"], start_from=WorkflowState.PLANNING)
    assert snap["state"] == WorkflowState.REFUSED.value
    assert snap["refusal_reason"]
    assert snap["report"] is None


@pytest.mark.asyncio
async def test_scenario_4_mcp_tool_failure_and_recovery(tmp_path):
    db, engine = _new_engine(tmp_path)
    run = db.create_run(
        question="Explain how the Model Context Protocol (MCP) separates read and write tools and handles failure recovery.",
        confidence_threshold=0.72,
        max_revisions=2,
        fault_injection={
            "simulate_mcp_timeout": True,
            "simulate_malformed_mcp_response": True,
        },
        llm_provider_override="fallback",
    )

    snap = await engine.execute(run["run_id"], start_from=WorkflowState.PLANNING)
    assert snap["state"] == WorkflowState.AWAITING_APPROVAL.value
    statuses = [t["status"] for t in snap["tool_calls_log"]]
    assert "timeout" in statuses
    assert "malformed" in statuses
    assert "ok" in statuses  # Recovered cleanly!


@pytest.mark.asyncio
async def test_scenario_5_malformed_llm_output_repair_and_unrecoverable(tmp_path):
    db, engine = _new_engine(tmp_path)

    # 5a. Recoverable malformed JSON on attempt 1 -> repair prompt recovers cleanly
    run_ok = db.create_run(
        question="Summarize test-time compute scaling, Process Reward Models, and why bounded critique loops need iteration caps.",
        confidence_threshold=0.72,
        max_revisions=2,
        fault_injection={"simulate_malformed_llm_output": True},
        llm_provider_override="fallback",
    )
    snap_ok = await engine.execute(run_ok["run_id"], start_from=WorkflowState.PLANNING)
    assert snap_ok["state"] == WorkflowState.AWAITING_APPROVAL.value
    event_types = [e["event_type"] for e in snap_ok["trace_events"]]
    assert "output_validation_error" in event_types
    assert "output_recovered" in event_types

    # 5b. Unrecoverable malformed JSON on every attempt -> safe FAILED state without crashing
    run_bad = db.create_run(
        question="Summarize test-time compute scaling and chain-of-thought prompting.",
        confidence_threshold=0.72,
        max_revisions=2,
        fault_injection={
            "simulate_malformed_llm_output": True,
            "simulate_unrecoverable_llm_failure": True,
        },
        llm_provider_override="fallback",
    )
    snap_bad = await engine.execute(run_bad["run_id"], start_from=WorkflowState.PLANNING)
    assert snap_bad["state"] == WorkflowState.FAILED.value
    assert "CriticAgent failed to produce valid CriticReview" in (snap_bad["error_message"] or "")
