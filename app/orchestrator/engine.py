"""LangGraph-powered Multi-Agent Orchestrator with explicit FSM guards, genuine MCP tools,
persistent SQLite HITL approvals, and separate Parallel READ / Serialized WRITE lanes.

Graph topology (compiled with `langgraph.graph.StateGraph`):
    START -> {planner | research | report | publish}  (restart-safe entry router)
    planner  -> {research | refuse}
    research -> {critic | refuse}
    critic   -> {research (bounded revision) | hitl_gate | report | refuse}
    report   -> hitl_gate  (unconditional mandatory PUBLISH_REPORT gate)
    hitl_gate -> END  (paused state persisted in SQLite)
    publish   -> END  (COMPLETED after server-side approval_id verification)
    refuse    -> END  (REFUSED terminal state)
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any, Literal, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from app.agents.critic import CriticAgent
from app.agents.planner import PlannerAgent
from app.agents.reporter import ReportAgent
from app.agents.researcher import ResearchAgent
from app.core.concurrency import rw_lanes
from app.core.config import settings
from app.core.schemas import (
    ALLOWED_TRANSITIONS,
    ApprovalDecision,
    ApprovalGateType,
    CriticReview,
    FinalReport,
    PlanOutput,
    ResearchFindings,
    TERMINAL_STATES,
    ToolAccessMode,
    WorkflowState,
)
from app.llm.client import LLMClient
from app.mcp_client.client import MCPResearchClient
from app.storage.db import Database

logger = logging.getLogger(__name__)


class InvalidTransitionError(RuntimeError):
    """Raised when attempting an illegal FSM state transition."""


class ResearchGraphState(TypedDict, total=False):
    """Typed state flowing through the LangGraph StateGraph nodes."""
    run_id: str
    question: str
    entry_state: str
    confidence_threshold: float
    max_revisions: int
    provider_override: Optional[str]
    kb_docs: list[dict[str, Any]]
    plan: Optional[dict[str, Any]]
    findings: Optional[dict[str, Any]]
    retrieved_sections: list[dict[str, Any]]
    critic: Optional[dict[str, Any]]
    critic_feedback: list[str]
    reviewer_feedback: list[str]
    report: Optional[dict[str, Any]]
    approval_id: Optional[str]
    human_override_note: str
    fault_injection: dict[str, Any]
    fault_state: dict[str, Any]
    pending_gate: Optional[dict[str, Any]]
    refusal_reason: str
    route: str


class OrchestratorEngine:
    """Runs, pauses, resumes, and audits multi-agent research review workflows using LangGraph."""

    GRAPH_RECURSION_LIMIT = 24

    def __init__(
        self,
        db: Optional[Database] = None,
        llm: Optional[LLMClient] = None,
        reports_dir: Optional[Path] = None,
    ):
        self.db = db or Database()
        self.llm = llm or LLMClient()
        self.reports_dir = Path(reports_dir) if reports_dir else settings.reports_dir
        self.planner = PlannerAgent(self.db, self.llm)
        self.researcher = ResearchAgent(self.db, self.llm)
        self.critic = CriticAgent(self.db, self.llm)
        self.reporter = ReportAgent(self.db, self.llm)
        self._active_tasks: dict[str, asyncio.Task[Any]] = {}
        self._run_locks: dict[str, asyncio.Lock] = {}

    def _lock_for(self, run_id: str) -> asyncio.Lock:
        if run_id not in self._run_locks:
            self._run_locks[run_id] = asyncio.Lock()
        return self._run_locks[run_id]

    def _transition(self, run_id: str, to_state: WorkflowState, actor: str, reason: str) -> None:
        run = self.db.get_run(run_id)
        if not run:
            raise ValueError(f"Unknown run_id: {run_id}")
        cur = WorkflowState(run["state"])
        if cur == to_state:
            return
        if to_state not in ALLOWED_TRANSITIONS.get(cur, set()):
            raise InvalidTransitionError(f"Illegal transition {cur.value} -> {to_state.value} for {run_id}")
        self.db.record_transition(run_id, cur.value, to_state.value, actor, reason)

    def _check_agent_budget(self, run_id: str) -> None:
        run = self.db.get_run(run_id)
        if not run:
            raise ValueError(f"Unknown run_id: {run_id}")
        if run["agent_calls"] >= settings.max_agent_calls:
            raise RuntimeError(
                f"Loop guard triggered: reached max_agent_calls ({settings.max_agent_calls})"
            )

    def _log_orchestrator_tool(self, run_id: str, actor: str):
        def callback(tool_name, access_mode, args, status, attempt, latency_ms, preview, err):
            self.db.record_tool_call(
                run_id=run_id,
                agent_name=actor,
                tool_name=tool_name,
                access_mode=access_mode,
                arguments=args,
                status=status,
                attempt=attempt,
                latency_ms=latency_ms,
                result_preview=preview,
                error_message=err,
            )
            self.db.increment_counter(run_id, "tool_calls", 1)
            self.db.add_trace(
                run_id,
                event_type="mcp_tool_call",
                actor=actor,
                level="info" if status == "ok" else "warning",
                message=f"MCP {tool_name} [{access_mode}] attempt {attempt}: {status} ({latency_ms} ms)"
                + (f" — {err[:160]}" if err else ""),
                payload={"tool": tool_name, "mode": access_mode, "status": status, "attempt": attempt, "latency_ms": latency_ms},
            )
        return callback

    async def discover_mcp_tools(self) -> list[dict[str, Any]]:
        async with MCPResearchClient.connect(db_path=self.db.db_path, reports_dir=self.reports_dir) as client:
            return client.list_discovered_tools()

    async def get_kb_overview(self) -> dict[str, Any]:
        async with MCPResearchClient.connect(db_path=self.db.db_path, reports_dir=self.reports_dir) as client:
            return await client.call_tool(
                "list_knowledge_base_documents",
                {},
                allowed_modes={ToolAccessMode.READ},
            )

    def launch_background(
        self,
        run_id: str,
        start_from: Optional[WorkflowState] = None,
        approval_id: Optional[str] = None,
        override_note: str = "",
    ) -> None:
        existing = self._active_tasks.get(run_id)
        if existing and not existing.done():
            return
        task = asyncio.create_task(
            self.execute(
                run_id,
                start_from=start_from,
                approval_id=approval_id,
                override_note=override_note,
            )
        )
        self._active_tasks[run_id] = task

    async def _request_approval_gate(
        self,
        *,
        run_id: str,
        mcp_client: MCPResearchClient,
        gate_type: ApprovalGateType,
        reason: str,
        summary: str,
        snapshot: dict[str, Any],
    ) -> dict[str, Any]:
        """Pause workflow by calling MCP write tool `request_human_approval` on the serialized WRITE lane."""
        receipt, write_stats = await rw_lanes.run_serialized_write(
            lambda: mcp_client.call_tool(
                "request_human_approval",
                {
                    "run_id": run_id,
                    "gate_type": gate_type.value,
                    "reason": reason,
                    "summary": summary,
                    "required_actions": ["APPROVED", "CHANGES_REQUESTED", "REJECTED"],
                    "evidence_snapshot_json": json.dumps(snapshot, ensure_ascii=False),
                },
                allowed_modes={ToolAccessMode.WRITE},
                on_attempt=self._log_orchestrator_tool(run_id, "Orchestrator"),
            )
        )
        self.db.add_trace(
            run_id,
            event_type="serialized_write",
            actor="Orchestrator",
            level="info",
            message=(
                f"WRITE Lane serialized request_human_approval "
                f"(wait={write_stats['wait_ms']} ms, exec={write_stats['exec_ms']} ms)"
            ),
            payload={"tool": "request_human_approval", **write_stats},
        )
        self._transition(run_id, WorkflowState.AWAITING_APPROVAL, "Orchestrator", reason)
        self.db.add_trace(
            run_id,
            event_type="approval_requested",
            actor="Orchestrator",
            level="warning",
            message=f"Paused at HITL gate {gate_type.value} (approval_id={receipt['approval_id']}): {reason}",
            payload=receipt,
        )
        return receipt

    # ------------------------------------------------------------------
    # LangGraph Construction
    # ------------------------------------------------------------------
    def _build_graph(self, mcp_client: Optional[MCPResearchClient] = None):
        """Build and compile the explicit LangGraph StateGraph."""

        async def planner_node(state: ResearchGraphState) -> dict[str, Any]:
            run_id = state["run_id"]
            self._check_agent_budget(run_id)
            self.db.increment_counter(run_id, "agent_calls", 1)

            plan = await self.planner.plan(
                run_id=run_id,
                question=state["question"],
                kb_docs=state.get("kb_docs", []),
                reviewer_feedback=state.get("reviewer_feedback", []),
                provider_override=state.get("provider_override"),
            )
            self.db.update_run_fields(run_id, plan=plan.model_dump())

            if not plan.in_scope:
                reason = plan.refusal_reason or "Request outside scope of the local AI Research Knowledge Base."
                return {"plan": plan.model_dump(), "refusal_reason": reason, "route": "refuse"}

            self._transition(
                run_id,
                WorkflowState.RESEARCHING,
                "PlannerAgent",
                f"Planned {len(plan.sub_tasks)} sub-tasks using {', '.join(plan.selected_tools)}",
            )
            return {"plan": plan.model_dump(), "route": "research"}

        async def research_node(state: ResearchGraphState) -> dict[str, Any]:
            assert mcp_client is not None
            run_id = state["run_id"]
            run_now = self.db.get_run(run_id)
            plan_data = state.get("plan") or (run_now or {}).get("plan")
            if not plan_data:
                self._transition(run_id, WorkflowState.PLANNING, "Orchestrator", "Missing plan; re-entering PLANNING")
                return {"route": "planner"}

            plan = PlanOutput.model_validate(plan_data)
            self._check_agent_budget(run_id)
            self.db.increment_counter(run_id, "agent_calls", 1)

            findings, retrieved_sections, updated_fs = await self.researcher.research(
                run_id=run_id,
                question=state["question"],
                plan=plan,
                mcp_client=mcp_client,
                critic_feedback=state.get("critic_feedback", []),
                reviewer_feedback=state.get("reviewer_feedback", []),
                fault_injection=state.get("fault_injection", {}),
                fault_state=state.get("fault_state", {}),
                max_tool_calls=settings.max_tool_calls,
                provider_override=state.get("provider_override"),
            )
            self.db.update_run_fields(
                run_id,
                findings=findings.model_dump(),
                fault_state=updated_fs,
            )

            if len(findings.claims) == 0:
                reason = (
                    "Local AI Research KB contains no sufficient grounded evidence to answer this request safely. "
                    "Refusing rather than fabricating unsupported facts."
                )
                return {
                    "findings": findings.model_dump(),
                    "retrieved_sections": retrieved_sections,
                    "fault_state": updated_fs,
                    "refusal_reason": reason,
                    "route": "refuse",
                }

            if not findings.has_sufficient_evidence:
                self.db.add_trace(
                    run_id,
                    event_type="partial_evidence_warning",
                    actor="ResearchAgent",
                    level="warning",
                    message=(
                        f"ResearchAgent noted partial evidence ({len(findings.claims)} claim(s) gathered, "
                        "missing secondary details); forwarding to CriticAgent for verification & confidence gating."
                    ),
                )

            self._transition(
                run_id,
                WorkflowState.CRITIQUING,
                "ResearchAgent",
                f"Gathered {len(findings.claims)} cited claims across {len(findings.documents_consulted)} PDFs",
            )
            return {
                "findings": findings.model_dump(),
                "retrieved_sections": retrieved_sections,
                "fault_state": updated_fs,
                "route": "critic",
            }

        async def critic_node(state: ResearchGraphState) -> dict[str, Any]:
            run_id = state["run_id"]
            run_now = self.db.get_run(run_id)
            assert run_now is not None
            findings_data = state.get("findings") or run_now.get("findings")
            if not findings_data:
                raise RuntimeError("Missing findings prior to CRITIQUING")
            findings = ResearchFindings.model_validate(findings_data)

            fi = dict(state.get("fault_injection") or run_now.get("fault_injection") or {})
            fs = dict(state.get("fault_state") or run_now.get("fault_state") or {})
            inject_malformed = bool(
                fi.get("simulate_malformed_llm_output") and not fs.get("llm_malformed_injected")
            )
            unrecoverable = bool(fi.get("simulate_unrecoverable_llm_failure"))
            if inject_malformed:
                fs["llm_malformed_injected"] = True
                self.db.update_run_fields(run_id, fault_state=fs)
                self.db.add_trace(
                    run_id,
                    event_type="fault_injected",
                    actor="system",
                    level="warning",
                    message="Fault scenario active: Critic will emit malformed non-JSON output on attempt 1 (tests Pydantic repair & retry).",
                )

            self._check_agent_budget(run_id)
            self.db.increment_counter(run_id, "agent_calls", 1)

            conf_threshold = float(state["confidence_threshold"])
            max_revisions = int(state["max_revisions"])
            review = await self.critic.review(
                run_id=run_id,
                question=state["question"],
                findings=findings,
                retrieved_sections=state.get("retrieved_sections", []),
                confidence_threshold=conf_threshold,
                revision_count=int(run_now["revision_count"]),
                inject_malformed_once=inject_malformed,
                unrecoverable_malformed=unrecoverable,
                provider_override=state.get("provider_override"),
            )
            self.db.update_run_fields(run_id, critic=review.model_dump())

            if review.verdict == "REFUSE_UNSUPPORTED":
                reason = review.rationale or "Critic determined request is unsupported by local KB evidence."
                return {"critic": review.model_dump(), "fault_state": fs, "refusal_reason": reason, "route": "refuse"}

            if review.verdict == "CONFLICT_ESCALATE" or review.contradictions_found:
                return {
                    "critic": review.model_dump(),
                    "fault_state": fs,
                    "route": "hitl_gate",
                    "pending_gate": {
                        "gate_type": ApprovalGateType.CONFLICT_EVIDENCE.value,
                        "reason": f"Conflicting evidence detected across KB sources (confidence={review.confidence_score:.2f}).",
                        "summary": review.rationale,
                        "snapshot": {
                            "contradictions": [c.model_dump() for c in review.contradictions_found],
                            "confidence_score": review.confidence_score,
                            "documents_consulted": findings.documents_consulted,
                        },
                    },
                }

            if review.verdict == "REVISE":
                if int(run_now["revision_count"]) < max_revisions:
                    rev_num = self.db.increment_counter(run_id, "revision_count", 1)
                    feedback = list(review.revision_instructions)
                    self._transition(
                        run_id,
                        WorkflowState.RESEARCHING,
                        "CriticAgent",
                        f"Revision {rev_num}/{max_revisions} requested: {'; '.join(feedback)[:180]}",
                    )
                    return {
                        "critic": review.model_dump(),
                        "fault_state": fs,
                        "critic_feedback": feedback,
                        "route": "research",
                    }
                return {
                    "critic": review.model_dump(),
                    "fault_state": fs,
                    "route": "hitl_gate",
                    "pending_gate": {
                        "gate_type": ApprovalGateType.MAX_REVISIONS.value,
                        "reason": f"Maximum revision cycles reached ({max_revisions}/{max_revisions}) without passing Critic.",
                        "summary": review.rationale,
                        "snapshot": {
                            "revision_count": int(run_now["revision_count"]),
                            "unsupported_claims": review.unsupported_claims,
                            "confidence_score": review.confidence_score,
                        },
                    },
                }

            if review.confidence_score < conf_threshold:
                return {
                    "critic": review.model_dump(),
                    "fault_state": fs,
                    "route": "hitl_gate",
                    "pending_gate": {
                        "gate_type": ApprovalGateType.LOW_CONFIDENCE.value,
                        "reason": (
                            f"Evidence confidence {review.confidence_score:.2f} is below configured "
                            f"threshold {conf_threshold:.2f}."
                        ),
                        "summary": review.rationale,
                        "snapshot": {
                            "confidence_score": review.confidence_score,
                            "confidence_threshold": conf_threshold,
                            "missing_evidence_gaps": review.missing_evidence_gaps,
                        },
                    },
                }

            self._transition(
                run_id,
                WorkflowState.REPORTING,
                "CriticAgent",
                f"Critic PASSED (confidence={review.confidence_score:.2f} >= {conf_threshold:.2f})",
            )
            return {"critic": review.model_dump(), "fault_state": fs, "route": "report"}

        async def report_node(state: ResearchGraphState) -> dict[str, Any]:
            run_id = state["run_id"]
            run_now = self.db.get_run(run_id)
            assert run_now is not None
            findings = ResearchFindings.model_validate(state.get("findings") or run_now["findings"])
            critic = CriticReview.model_validate(state.get("critic") or run_now["critic"])

            self._check_agent_budget(run_id)
            self.db.increment_counter(run_id, "agent_calls", 1)

            report = await self.reporter.draft(
                run_id=run_id,
                question=state["question"],
                findings=findings,
                critic=critic,
                human_override_note=state.get("human_override_note", ""),
                provider_override=state.get("provider_override"),
            )
            self.db.update_run_fields(run_id, report=report.model_dump())

            return {
                "report": report.model_dump(),
                "pending_gate": {
                    "gate_type": ApprovalGateType.PUBLISH_REPORT.value,
                    "reason": "Final research report drafted. Explicit human approval is required before publishing.",
                    "summary": (
                        f"Draft '{report.title}' ready with confidence {report.confidence_score:.2f} "
                        f"({report.confidence_label}), {len(report.references)} citations, and "
                        f"{len(report.unresolved_questions)} unresolved question(s)."
                    ),
                    "snapshot": {
                        "title": report.title,
                        "confidence_score": report.confidence_score,
                        "confidence_label": report.confidence_label,
                        "reference_count": len(report.references),
                        "contradictions_count": len(report.contradictions_and_caveats),
                    },
                },
            }

        async def hitl_gate_node(state: ResearchGraphState) -> dict[str, Any]:
            assert mcp_client is not None
            gate = state.get("pending_gate")
            if not gate:
                raise RuntimeError("hitl_gate_node invoked without pending_gate metadata")
            await self._request_approval_gate(
                run_id=state["run_id"],
                mcp_client=mcp_client,
                gate_type=ApprovalGateType(gate["gate_type"]),
                reason=gate["reason"],
                summary=gate["summary"],
                snapshot=gate.get("snapshot", {}),
            )
            return {}

        async def publish_node(state: ResearchGraphState) -> dict[str, Any]:
            assert mcp_client is not None
            run_id = state["run_id"]
            approval_id = state.get("approval_id")
            if not approval_id:
                raise PermissionError("Cannot publish report without an approved PUBLISH_REPORT approval_id.")
            run_now = self.db.get_run(run_id)
            report_data = state.get("report") or (run_now or {}).get("report")
            if not report_data:
                raise RuntimeError("Missing drafted report payload before PUBLISHING.")

            report = FinalReport.model_validate(report_data)
            receipt, write_stats = await rw_lanes.run_serialized_write(
                lambda: mcp_client.call_tool(
                    "save_research_report",
                    {
                        "run_id": run_id,
                        "approval_id": approval_id,
                        "report_json": report.model_dump_json(),
                    },
                    allowed_modes={ToolAccessMode.WRITE},
                    on_attempt=self._log_orchestrator_tool(run_id, "Orchestrator"),
                )
            )
            self.db.add_trace(
                run_id,
                event_type="serialized_write",
                actor="Orchestrator",
                level="info",
                message=(
                    f"WRITE Lane serialized save_research_report "
                    f"(wait={write_stats['wait_ms']} ms, exec={write_stats['exec_ms']} ms)"
                ),
                payload={"tool": "save_research_report", **write_stats},
            )
            self._transition(
                run_id,
                WorkflowState.COMPLETED,
                "Orchestrator",
                f"Published approved report {receipt['report_id']} (approval={approval_id})",
            )
            self.db.add_trace(
                run_id,
                event_type="report_published",
                actor="Orchestrator",
                level="info",
                message=f"Final report saved to {receipt['file_path_md']}",
                payload=receipt,
            )
            return {}

        async def refuse_node(state: ResearchGraphState) -> dict[str, Any]:
            run_id = state["run_id"]
            reason = state.get("refusal_reason") or "Unsupported request refused safely."
            self.db.update_run_fields(run_id, refusal_reason=reason)
            run_now = self.db.get_run(run_id)
            cur = WorkflowState((run_now or {}).get("state", "PLANNING"))
            actor = (
                "PlannerAgent"
                if cur == WorkflowState.PLANNING
                else ("ResearchAgent" if cur == WorkflowState.RESEARCHING else "CriticAgent")
            )
            self._transition(run_id, WorkflowState.REFUSED, actor, reason)
            return {}

        # Conditional edge routers
        def route_entry(state: ResearchGraphState) -> Literal["planner_step", "research_step", "report_step", "publish_step"]:
            entry = state.get("entry_state", WorkflowState.PLANNING.value)
            return {
                WorkflowState.PLANNING.value: "planner_step",
                WorkflowState.RESEARCHING.value: "research_step",
                WorkflowState.REPORTING.value: "report_step",
                WorkflowState.PUBLISHING.value: "publish_step",
            }.get(entry, "planner_step")  # type: ignore[return-value]

        def route_after_plan(state: ResearchGraphState) -> Literal["research_step", "refuse_step"]:
            return "refuse_step" if state.get("route") == "refuse" else "research_step"

        def route_after_research(state: ResearchGraphState) -> Literal["planner_step", "critic_step", "refuse_step"]:
            r = state.get("route", "critic")
            if r == "planner":
                return "planner_step"
            return "refuse_step" if r == "refuse" else "critic_step"

        def route_after_critic(
            state: ResearchGraphState,
        ) -> Literal["research_step", "hitl_gate", "report_step", "refuse_step"]:
            r = state.get("route", "report")
            return {
                "research": "research_step",
                "hitl_gate": "hitl_gate",
                "report": "report_step",
                "refuse": "refuse_step",
            }.get(r, "report_step")  # type: ignore[return-value]

        builder = StateGraph(ResearchGraphState)
        builder.add_node("planner_step", planner_node)
        builder.add_node("research_step", research_node)
        builder.add_node("critic_step", critic_node)
        builder.add_node("report_step", report_node)
        builder.add_node("hitl_gate", hitl_gate_node)
        builder.add_node("publish_step", publish_node)
        builder.add_node("refuse_step", refuse_node)

        builder.add_conditional_edges(START, route_entry)
        builder.add_conditional_edges("planner_step", route_after_plan)
        builder.add_conditional_edges("research_step", route_after_research)
        builder.add_conditional_edges("critic_step", route_after_critic)
        # Mandatory HITL publish gate — Report CANNOT bypass human approval!
        builder.add_edge("report_step", "hitl_gate")
        builder.add_edge("hitl_gate", END)
        builder.add_edge("publish_step", END)
        builder.add_edge("refuse_step", END)

        return builder.compile()

    def get_langgraph_mermaid(self) -> str:
        """Return the real Mermaid graph topology generated by LangGraph."""
        compiled = self._build_graph(mcp_client=None)
        return compiled.get_graph().draw_mermaid()

    # ------------------------------------------------------------------
    # Execution Entrypoint
    # ------------------------------------------------------------------
    async def execute(
        self,
        run_id: str,
        *,
        start_from: Optional[WorkflowState] = None,
        approval_id: Optional[str] = None,
        override_note: str = "",
    ) -> dict[str, Any]:
        """Run the compiled LangGraph StateGraph until AWAITING_APPROVAL or a terminal state."""
        async with self._lock_for(run_id):
            t_start = time.perf_counter()
            run = self.db.get_run(run_id)
            if not run:
                raise ValueError(f"Unknown run_id: {run_id}")

            cur_state = WorkflowState(run["state"])
            if cur_state in TERMINAL_STATES:
                return self.db.get_full_run_snapshot(run_id)  # type: ignore[return-value]

            target_entry = start_from or (
                WorkflowState.PLANNING if cur_state == WorkflowState.CREATED else cur_state
            )

            try:
                async with MCPResearchClient.connect(
                    db_path=self.db.db_path,
                    reports_dir=self.reports_dir,
                ) as mcp_client:
                    self.db.add_trace(
                        run_id,
                        event_type="mcp_connected",
                        actor="Orchestrator",
                        level="info",
                        message=(
                            f"Connected to MCP server over stdio JSON-RPC 2.0; discovered "
                            f"{len(mcp_client.discovered_tools)} tools: "
                            f"{', '.join(sorted(mcp_client.discovered_tools.keys()))}"
                        ),
                        payload={"tools": sorted(mcp_client.discovered_tools.keys())},
                    )

                    kb_docs_resp = await mcp_client.call_tool(
                        "list_knowledge_base_documents",
                        {},
                        allowed_modes={ToolAccessMode.READ},
                        on_attempt=self._log_orchestrator_tool(run_id, "Orchestrator"),
                    )
                    kb_docs = kb_docs_resp.get("documents", [])

                    if WorkflowState(run["state"]) != target_entry:
                        self._transition(run_id, target_entry, "Orchestrator", f"Entering {target_entry.value}")

                    self.db.add_trace(
                        run_id,
                        event_type="langgraph_started",
                        actor="Orchestrator",
                        level="info",
                        message=(
                            f"Invoking compiled LangGraph StateGraph from node '{target_entry.value}' "
                            f"(recursion_limit={self.GRAPH_RECURSION_LIMIT})"
                        ),
                        payload={"entry_state": target_entry.value, "framework": "langgraph"},
                    )

                    graph = self._build_graph(mcp_client=mcp_client)
                    initial_state: ResearchGraphState = {
                        "run_id": run_id,
                        "question": run["question"],
                        "entry_state": target_entry.value,
                        "confidence_threshold": float(run["confidence_threshold"]),
                        "max_revisions": int(run["max_revisions"]),
                        "provider_override": run.get("llm_provider_override"),
                        "kb_docs": kb_docs,
                        "plan": run.get("plan"),
                        "findings": run.get("findings"),
                        "retrieved_sections": [],
                        "critic": run.get("critic"),
                        "critic_feedback": [],
                        "reviewer_feedback": list(run.get("reviewer_feedback_history") or []),
                        "report": run.get("report"),
                        "approval_id": approval_id,
                        "human_override_note": override_note,
                        "fault_injection": dict(run.get("fault_injection") or {}),
                        "fault_state": dict(run.get("fault_state") or {}),
                    }
                    await graph.ainvoke(
                        initial_state,
                        config={"recursion_limit": self.GRAPH_RECURSION_LIMIT},
                    )
            except BaseException as exc:
                if isinstance(exc, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
                    raise
                root_exc = exc
                while isinstance(root_exc, BaseExceptionGroup) and root_exc.exceptions:
                    root_exc = root_exc.exceptions[0]
                err_msg = str(root_exc).strip() or f"{type(root_exc).__name__} (no error detail provided)"
                logger.exception("Run %s encountered error: %s", run_id, err_msg)
                latest = self.db.get_run(run_id)
                if latest and WorkflowState(latest["state"]) not in TERMINAL_STATES:
                    self.db.update_run_fields(run_id, error_message=err_msg)
                    self._transition(run_id, WorkflowState.FAILED, "Orchestrator", err_msg[:300])
                self.db.add_trace(
                    run_id,
                    event_type="workflow_error",
                    actor="Orchestrator",
                    level="error",
                    message=f"Workflow transitioned safely to FAILED: {err_msg}",
                )
            finally:
                elapsed = int((time.perf_counter() - t_start) * 1000)
                self.db.add_elapsed_ms(run_id, elapsed)

            return self.db.get_full_run_snapshot(run_id)  # type: ignore[return-value]

    async def submit_human_decision(
        self,
        *,
        run_id: str,
        approval_id: str,
        decision: str,
        reviewer_comment: str = "",
        wait: bool = False,
    ) -> dict[str, Any]:
        """Persist human decision in SQLite and resume the paused LangGraph workflow safely."""
        run = self.db.get_run(run_id)
        if not run:
            raise ValueError(f"Unknown run_id: {run_id}")
        if WorkflowState(run["state"]) != WorkflowState.AWAITING_APPROVAL:
            raise ValueError(f"Run {run_id} is not awaiting approval (current state: {run['state']})")

        appr = self.db.get_approval(approval_id)
        if not appr or appr["run_id"] != run_id:
            raise ValueError(f"Approval {approval_id} not found for run {run_id}")
        if appr["status"] != ApprovalDecision.PENDING.value:
            raise ValueError(f"Approval {approval_id} was already decided: {appr['status']}")

        updated = self.db.decide_approval(approval_id, decision, reviewer_comment)
        assert updated is not None
        gate_type = ApprovalGateType(updated["gate_type"])

        self.db.add_trace(
            run_id,
            event_type="human_decision",
            actor="HumanReviewer",
            level="info" if decision == "APPROVED" else "warning",
            message=(
                f"Decision '{decision}' on {gate_type.value} ({approval_id})"
                + (f": {reviewer_comment}" if reviewer_comment else "")
            ),
            payload={"approval_id": approval_id, "gate_type": gate_type.value, "decision": decision, "comment": reviewer_comment},
        )

        if decision == ApprovalDecision.REJECTED.value:
            reason = reviewer_comment.strip() or f"Rejected by human reviewer at gate {gate_type.value}."
            self.db.update_run_fields(run_id, refusal_reason=reason)
            self._transition(run_id, WorkflowState.REJECTED, "HumanReviewer", reason)
            return self.db.get_full_run_snapshot(run_id)  # type: ignore[return-value]

        if decision == ApprovalDecision.CHANGES_REQUESTED.value:
            rounds = self.db.increment_counter(run_id, "human_change_rounds", 1)
            if rounds > settings.max_human_change_rounds:
                reason = f"Exceeded max_human_change_rounds ({settings.max_human_change_rounds}); stopping safely."
                self.db.update_run_fields(run_id, refusal_reason=reason)
                self._transition(run_id, WorkflowState.REJECTED, "Orchestrator", reason)
                return self.db.get_full_run_snapshot(run_id)  # type: ignore[return-value]

            fb_hist = list(run.get("reviewer_feedback_history") or [])
            note = reviewer_comment.strip() or "Expand source verification and address open gaps."
            fb_hist.append(note)
            self.db.update_run_fields(run_id, reviewer_feedback_history=fb_hist)
            self._transition(
                run_id,
                WorkflowState.RESEARCHING,
                "HumanReviewer",
                f"Requested changes (round {rounds}/{settings.max_human_change_rounds}): {note[:160]}",
            )
            if wait:
                return await self.execute(run_id, start_from=WorkflowState.RESEARCHING)
            self.launch_background(run_id, start_from=WorkflowState.RESEARCHING)
            return self.db.get_full_run_snapshot(run_id)  # type: ignore[return-value]

        note = reviewer_comment.strip() or f"Approved at {gate_type.value} gate"
        if gate_type == ApprovalGateType.PUBLISH_REPORT:
            self._transition(run_id, WorkflowState.PUBLISHING, "HumanReviewer", note)
            if wait:
                return await self.execute(
                    run_id,
                    start_from=WorkflowState.PUBLISHING,
                    approval_id=approval_id,
                    override_note=note,
                )
            self.launch_background(
                run_id,
                start_from=WorkflowState.PUBLISHING,
                approval_id=approval_id,
                override_note=note,
            )
        else:
            self._transition(run_id, WorkflowState.REPORTING, "HumanReviewer", f"Approved to draft report: {note}")
            if wait:
                return await self.execute(run_id, start_from=WorkflowState.REPORTING, override_note=note)
            self.launch_background(run_id, start_from=WorkflowState.REPORTING, override_note=note)

        return self.db.get_full_run_snapshot(run_id)  # type: ignore[return-value]
