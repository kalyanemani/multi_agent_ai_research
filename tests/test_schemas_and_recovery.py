"""Unit tests for JSON extraction, Pydantic schema guards, and FSM transitions."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.agents.base import extract_json_object
from app.core.schemas import ALLOWED_TRANSITIONS, PlanOutput, WorkflowState


def test_extract_json_from_fences_and_prose():
    raw = "Sure! Here is the JSON:\n```json\n{\"in_scope\": true, \"x\": 1}\n```\nHope that helps."
    assert extract_json_object(raw) == '{"in_scope": true, "x": 1}'


def test_plan_requires_subtasks_when_in_scope():
    with pytest.raises(ValidationError):
        PlanOutput(
            in_scope=True,
            research_intent="Check RAG metrics",
            sub_tasks=[],
            reasoning_summary="Should fail validation because no subtasks.",
        )


def test_no_direct_skip_from_planning_to_publishing():
    assert WorkflowState.PUBLISHING not in ALLOWED_TRANSITIONS[WorkflowState.PLANNING]
    assert WorkflowState.PUBLISHING not in ALLOWED_TRANSITIONS[WorkflowState.REPORTING]
    assert WorkflowState.PUBLISHING in ALLOWED_TRANSITIONS[WorkflowState.AWAITING_APPROVAL]


def test_langgraph_topology_compiles_with_mandatory_hitl_edge(tmp_path):
    from app.orchestrator.engine import OrchestratorEngine
    from app.storage.db import Database

    eng = OrchestratorEngine(db=Database(db_path=tmp_path / "lg.db"))
    mermaid = eng.get_langgraph_mermaid()
    for node in ("planner_step", "research_step", "critic_step", "report_step", "hitl_gate", "publish_step", "refuse_step"):
        assert node in mermaid
    assert "report_step --> hitl_gate" in mermaid

