"""Validated Pydantic v2 schemas for states, agents, MCP tools, and HITL."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Explicit Finite State Machine
# ---------------------------------------------------------------------------
class WorkflowState(str, Enum):
    CREATED = "CREATED"
    PLANNING = "PLANNING"
    RESEARCHING = "RESEARCHING"
    CRITIQUING = "CRITIQUING"
    REPORTING = "REPORTING"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    PUBLISHING = "PUBLISHING"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    REFUSED = "REFUSED"
    FAILED = "FAILED"


TERMINAL_STATES = {
    WorkflowState.COMPLETED,
    WorkflowState.REJECTED,
    WorkflowState.REFUSED,
    WorkflowState.FAILED,
}

ALLOWED_TRANSITIONS: dict[WorkflowState, set[WorkflowState]] = {
    WorkflowState.CREATED: {WorkflowState.PLANNING, WorkflowState.FAILED},
    WorkflowState.PLANNING: {
        WorkflowState.RESEARCHING,
        WorkflowState.REFUSED,
        WorkflowState.FAILED,
    },
    WorkflowState.RESEARCHING: {
        WorkflowState.CRITIQUING,
        WorkflowState.REFUSED,
        WorkflowState.FAILED,
    },
    WorkflowState.CRITIQUING: {
        WorkflowState.RESEARCHING,
        WorkflowState.REPORTING,
        WorkflowState.AWAITING_APPROVAL,
        WorkflowState.REFUSED,
        WorkflowState.FAILED,
    },
    WorkflowState.REPORTING: {
        WorkflowState.AWAITING_APPROVAL,
        WorkflowState.FAILED,
    },
    WorkflowState.AWAITING_APPROVAL: {
        WorkflowState.PLANNING,
        WorkflowState.RESEARCHING,
        WorkflowState.REPORTING,
        WorkflowState.PUBLISHING,
        WorkflowState.REJECTED,
        WorkflowState.REFUSED,
        WorkflowState.FAILED,
    },
    WorkflowState.PUBLISHING: {WorkflowState.COMPLETED, WorkflowState.FAILED},
    WorkflowState.COMPLETED: set(),
    WorkflowState.REJECTED: set(),
    WorkflowState.REFUSED: set(),
    WorkflowState.FAILED: set(),
}


class ApprovalGateType(str, Enum):
    CONFLICT_EVIDENCE = "CONFLICT_EVIDENCE"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    MAX_REVISIONS = "MAX_REVISIONS"
    PUBLISH_REPORT = "PUBLISH_REPORT"


class ApprovalDecision(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    CHANGES_REQUESTED = "CHANGES_REQUESTED"


class ToolAccessMode(str, Enum):
    READ = "READ"
    WRITE = "WRITE"


# ---------------------------------------------------------------------------
# Run Request & Fault Injection Config
# ---------------------------------------------------------------------------
class FaultInjectionConfig(BaseModel):
    simulate_mcp_timeout: bool = Field(
        default=False,
        description="Simulates a timeout on the first search_knowledge_base MCP call.",
    )
    simulate_malformed_mcp_response: bool = Field(
        default=False,
        description="Simulates a malformed JSON payload on the first get_document_section MCP call.",
    )
    simulate_malformed_llm_output: bool = Field(
        default=False,
        description="Simulates malformed non-JSON agent output on the first Critic call (tests repair/retry).",
    )
    simulate_unrecoverable_llm_failure: bool = Field(
        default=False,
        description="If true alongside malformed_llm_output, fails every attempt to verify safe FAILED state.",
    )


class RunCreateRequest(BaseModel):
    question: str = Field(..., min_length=8, max_length=1200)
    confidence_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    max_revisions: Optional[int] = Field(default=None, ge=0, le=5)
    llm_provider_override: Optional[Literal["auto", "ollama", "groq", "fallback"]] = None
    fault_injection: FaultInjectionConfig = Field(default_factory=FaultInjectionConfig)


class ApprovalDecisionRequest(BaseModel):
    decision: Literal["APPROVED", "REJECTED", "CHANGES_REQUESTED"]
    reviewer_comment: str = Field(default="", max_length=1500)


# ---------------------------------------------------------------------------
# Agent Structured Output Schemas (strictly validated)
# ---------------------------------------------------------------------------
class SubTask(BaseModel):
    id: str = Field(..., min_length=1)
    objective: str = Field(..., min_length=5)
    search_query: str = Field(..., min_length=2)
    recommended_tool: Literal[
        "search_knowledge_base",
        "get_document_section",
        "list_knowledge_base_documents",
    ] = "search_knowledge_base"
    completion_criterion: str = Field(..., min_length=4)


class PlanOutput(BaseModel):
    in_scope: bool = Field(
        ...,
        description="False only if the question is clearly outside AI research / local KB scope.",
    )
    refusal_reason: str = Field(default="")
    research_intent: str = Field(..., min_length=5)
    sub_tasks: list[SubTask] = Field(default_factory=list, max_length=4)
    selected_tools: list[str] = Field(default_factory=list)
    completion_criteria: list[str] = Field(default_factory=list)
    risk_flags: list[str] = Field(default_factory=list)
    reasoning_summary: str = Field(..., min_length=5)

    @field_validator("sub_tasks")
    @classmethod
    def check_tasks_when_in_scope(cls, v: list[SubTask], info):
        if info.data.get("in_scope") and len(v) == 0:
            raise ValueError("in_scope=True requires at least one sub_task")
        return v


class Citation(BaseModel):
    doc_id: str
    doc_title: str
    section_id: str
    section_title: str
    page_range: str
    verbatim_quote: str = Field(..., min_length=10)
    stance: Literal["supporting", "contrasting", "neutral", "limitation"] = "supporting"


class Claim(BaseModel):
    claim_id: str
    statement: str = Field(..., min_length=10)
    citations: list[Citation] = Field(default_factory=list)
    evidence_strength: Literal["strong", "moderate", "weak", "none"] = "moderate"
    topic_tag: str = Field(default="general")


class EvidenceConflict(BaseModel):
    conflict_id: str
    topic: str
    position_a: str
    source_a: str
    position_b: str
    source_b: str
    severity: Literal["high", "medium", "low"] = "high"
    explanation: str


class ResearchFindings(BaseModel):
    summary: str = Field(..., min_length=10)
    claims: list[Claim] = Field(default_factory=list)
    conflicts_observed: list[EvidenceConflict] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    documents_consulted: list[str] = Field(default_factory=list)
    sections_read: list[str] = Field(default_factory=list)
    has_sufficient_evidence: bool = True
    grounding_notes: str = Field(default="")


class ClaimAudit(BaseModel):
    claim_id: str
    supported: bool
    citation_valid: bool
    issue: str = ""


class CriticReview(BaseModel):
    verdict: Literal["PASS", "REVISE", "CONFLICT_ESCALATE", "REFUSE_UNSUPPORTED"]
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    claim_audits: list[ClaimAudit] = Field(default_factory=list)
    contradictions_found: list[EvidenceConflict] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    missing_evidence_gaps: list[str] = Field(default_factory=list)
    revision_instructions: list[str] = Field(default_factory=list)
    rationale: str = Field(..., min_length=10)


class ReportSection(BaseModel):
    heading: str
    content: str
    citations_used: list[str] = Field(default_factory=list)


class FinalReport(BaseModel):
    title: str
    question: str
    executive_summary: str
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    confidence_label: Literal["HIGH", "MEDIUM", "LOW"]
    verdict_basis: str
    sections: list[ReportSection] = Field(default_factory=list)
    evidence_comparison: list[dict[str, str]] = Field(default_factory=list)
    contradictions_and_caveats: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Validated MCP Tool Output Schemas (Client-side validation)
# ---------------------------------------------------------------------------
class KBDocumentMeta(BaseModel):
    doc_id: str
    title: str
    authors: str
    year: int
    page_count: int
    topics: list[str]
    section_count: int
    source_file: str


class KBSearchHit(BaseModel):
    doc_id: str
    doc_title: str
    section_id: str
    section_title: str
    page_range: str
    score: float
    snippet: str
    stance_tags: list[str] = Field(default_factory=list)
    bm25_score: Optional[float] = None
    dense_score: Optional[float] = None
    rrf_score: Optional[float] = None


class KBSearchResult(BaseModel):
    query: str
    total_hits: int
    hits: list[KBSearchHit]
    searched_documents: int
    retrieval_mode: str = "bm25"
    vector_db: str = "none"
    embedding_model: Optional[str] = None


class KBSectionResult(BaseModel):
    doc_id: str
    doc_title: str
    section_id: str
    section_title: str
    page_range: str
    content: str
    key_findings: list[str] = Field(default_factory=list)
    stance_tags: list[str] = Field(default_factory=list)
    references: list[str] = Field(default_factory=list)


class ApprovalRequestReceipt(BaseModel):
    approval_id: str
    run_id: str
    gate_type: str
    status: str
    reason: str
    required_actions: list[str]
    created_at: str


class SaveReportReceipt(BaseModel):
    saved: bool
    report_id: str
    run_id: str
    approval_id: str
    file_path_md: str
    file_path_json: str
    saved_at: str


class KBDocumentListResult(BaseModel):
    document_count: int
    total_pages: int
    documents: list[KBDocumentMeta]


class ApprovalStatusResult(BaseModel):
    approval_id: str
    run_id: str
    gate_type: str
    status: str
    reason: str
    summary: str
    required_actions: list[str]
    evidence_snapshot: dict[str, Any] = Field(default_factory=dict)
    reviewer_comment: Optional[str] = None
    created_at: str
    decided_at: Optional[str] = None
