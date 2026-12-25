"""Genuine Model Context Protocol (MCP) Server running over stdio JSON-RPC 2.0.

Exposes 6 validated tools (4 read-only, 2 write):
  READ-ONLY:
    - list_knowledge_base_documents
    - search_knowledge_base
    - get_document_section
    - get_approval_status
  WRITE:
    - request_human_approval
    - save_research_report  (HARD-GATED: verifies APPROVED PUBLISH_REPORT in SQLite)

All diagnostic logs go strictly to stderr so stdout remains clean JSON-RPC 2.0.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

# Ensure repository root is importable when launched as a subprocess
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from app.core.schemas import (  # noqa: E402
    ApprovalDecision,
    ApprovalGateType,
    FinalReport,
    utc_now_iso,
)
from app.storage.db import Database  # noqa: E402
from mcp_server.kb_index import KnowledgeBaseIndex  # noqa: E402

# Log strictly to stderr to protect stdio JSON-RPC stream
logging.basicConfig(
    level=logging.INFO,
    format="[MCP-Server] %(levelname)s %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("mcp_server")

# Resolve configurable paths (supports isolated pytest runs)
DB_PATH = Path(os.environ.get("MCP_DB_PATH", str(REPO_ROOT / "data" / "research_review.db")))
PDF_DIR = Path(os.environ.get("MCP_KB_PDF_DIR", str(REPO_ROOT / "knowledge_base" / "pdfs")))
INDEX_PATH = Path(os.environ.get("MCP_KB_INDEX_PATH", str(REPO_ROOT / "knowledge_base" / "index" / "kb_index.json")))
CHROMA_DIR = Path(os.environ.get("MCP_CHROMA_DIR", str(REPO_ROOT / "knowledge_base" / "chroma_db")))
OLLAMA_BASE_URL = os.environ.get("MCP_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_EMBED_MODEL = os.environ.get("MCP_OLLAMA_EMBED_MODEL", "bge-m3")
REPORTS_DIR = Path(os.environ.get("MCP_REPORTS_DIR", str(REPO_ROOT / "outputs" / "reports")))

db = Database(db_path=DB_PATH)
kb = KnowledgeBaseIndex(
    pdf_dir=PDF_DIR,
    index_path=INDEX_PATH,
    chroma_dir=CHROMA_DIR,
    ollama_base_url=OLLAMA_BASE_URL,
    embed_model=OLLAMA_EMBED_MODEL,
)

mcp = FastMCP(
    "ai-research-review-mcp",
    instructions=(
        "Local AI Research Review MCP Server. Read-only tools query the indexed PDF "
        "knowledge base; write tools create human approval gates and persist approved reports."
    ),
)


def _json_str(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _render_report_markdown(report: FinalReport, run_id: str, approval_id: str) -> str:
    lines = [
        f"# {report.title}",
        "",
        f"- **Run ID:** `{run_id}`",
        f"- **Publish Approval ID:** `{approval_id}`",
        f"- **Confidence:** {report.confidence_score:.2f} ({report.confidence_label})",
        f"- **Generated At:** {report.generated_at}",
        f"- **Critic Verdict Basis:** {report.verdict_basis}",
        "",
        "## Research Question",
        report.question,
        "",
        "## Executive Summary",
        report.executive_summary,
        "",
    ]
    for sec in report.sections:
        lines.extend([f"## {sec.heading}", sec.content, ""])
        if sec.citations_used:
            lines.append(f"*Citations:* {', '.join(sec.citations_used)}")
            lines.append("")

    if report.evidence_comparison:
        lines.extend(["## Evidence Comparison", ""])
        headers = list(report.evidence_comparison[0].keys())
        lines.append("| " + " | ".join(headers) + " |")
        lines.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in report.evidence_comparison:
            lines.append("| " + " | ".join(str(row.get(h, "")).replace("|", "/") for h in headers) + " |")
        lines.append("")

    if report.contradictions_and_caveats:
        lines.append("## Contradictions & Caveats")
        for c in report.contradictions_and_caveats:
            lines.append(f"- {c}")
        lines.append("")

    if report.unresolved_questions:
        lines.append("## Unresolved Questions")
        for q in report.unresolved_questions:
            lines.append(f"- {q}")
        lines.append("")

    if report.references:
        lines.append("## References")
        for ref in report.references:
            lines.append(f"- {ref}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------
# READ-ONLY TOOLS
# ---------------------------------------------------------------------------
@mcp.tool()
def list_knowledge_base_documents() -> str:
    """[READ-ONLY] List all indexed local AI research PDF documents and their metadata."""
    docs = kb.list_documents()
    total_pages = sum(d["page_count"] for d in docs)
    return _json_str({
        "document_count": len(docs),
        "total_pages": total_pages,
        "documents": docs,
    })


@mcp.tool()
def search_knowledge_base(
    query: str,
    top_k: int = 5,
    doc_id_filter: Optional[str] = None,
    simulate_timeout: bool = False,
) -> str:
    """[READ-ONLY] Search the indexed PDF AI research knowledge base using BM25 scoring.

    Args:
        query: Research search query (keywords or natural-language question).
        top_k: Maximum number of matching sections to return (1-12).
        doc_id_filter: Optional document ID filter such as DOC-01.
        simulate_timeout: Controlled fault-injection flag to simulate a slow/timed-out MCP tool.
    """
    if not query or len(query.strip()) < 2:
        raise ValueError("query must contain at least 2 non-whitespace characters")
    if top_k < 1 or top_k > 12:
        raise ValueError("top_k must be between 1 and 12")
    if simulate_timeout:
        logger.warning("Fault injection triggered: sleeping 12s to simulate MCP timeout")
        time.sleep(12.0)

    result = kb.search(query=query.strip(), top_k=top_k, doc_id_filter=doc_id_filter)
    return _json_str(result)


@mcp.tool()
def get_document_section(
    doc_id: str,
    section_id: str,
    simulate_malformed: bool = False,
) -> str:
    """[READ-ONLY] Retrieve full text, page range, key findings, and references for a section.

    Args:
        doc_id: Document identifier (e.g., DOC-01).
        section_id: Section identifier (e.g., SEC-1.2).
        simulate_malformed: Controlled fault-injection flag returning corrupt non-JSON data.
    """
    if simulate_malformed:
        logger.warning("Fault injection triggered: returning malformed payload for %s/%s", doc_id, section_id)
        return "{malformed_json: [unterminated_payload"

    sec = kb.get_section(doc_id=doc_id.strip(), section_id=section_id.strip())
    if sec is None:
        raise ValueError(f"Section not found: doc_id={doc_id}, section_id={section_id}")
    return _json_str(sec)


@mcp.tool()
def get_approval_status(approval_id: str) -> str:
    """[READ-ONLY] Inspect the current persisted status of a human-in-the-loop approval request."""
    rec = db.get_approval(approval_id=approval_id.strip())
    if rec is None:
        raise ValueError(f"Approval request not found: {approval_id}")
    return _json_str(rec)


# ---------------------------------------------------------------------------
# WRITE TOOLS (Stateful / Approval-Gated)
# ---------------------------------------------------------------------------
@mcp.tool()
def request_human_approval(
    run_id: str,
    gate_type: str,
    reason: str,
    summary: str,
    required_actions: Optional[list[str]] = None,
    evidence_snapshot_json: str | dict[str, Any] = "{}",
) -> str:
    """[WRITE] Persist a mandatory human-in-the-loop approval request in SQLite and pause workflow.

    Args:
        run_id: Workflow run identifier.
        gate_type: One of CONFLICT_EVIDENCE, LOW_CONFIDENCE, MAX_REVISIONS, PUBLISH_REPORT.
        reason: Concise reason why human approval is required.
        summary: Detailed review summary shown to the human evaluator.
        required_actions: Permitted reviewer decisions.
        evidence_snapshot_json: JSON string or object capturing claims/conflicts/draft snapshot.
    """
    valid_gates = {g.value for g in ApprovalGateType}
    if gate_type not in valid_gates:
        raise ValueError(f"Invalid gate_type '{gate_type}'. Expected one of {sorted(valid_gates)}")
    run = db.get_run(run_id)
    if not run:
        raise ValueError(f"Unknown run_id: {run_id}")
    if isinstance(evidence_snapshot_json, dict):
        snapshot = evidence_snapshot_json
    else:
        try:
            snapshot = json.loads(evidence_snapshot_json) if evidence_snapshot_json else {}
        except json.JSONDecodeError as exc:
            raise ValueError(f"evidence_snapshot_json must be valid JSON: {exc}") from exc

    actions = required_actions or ["APPROVED", "CHANGES_REQUESTED", "REJECTED"]
    appr = db.create_approval_request(
        run_id=run_id,
        gate_type=gate_type,
        reason=reason,
        summary=summary,
        required_actions=actions,
        evidence_snapshot=snapshot,
    )
    logger.info("Created approval gate %s (%s) for run %s", appr["approval_id"], gate_type, run_id)
    return _json_str({
        "approval_id": appr["approval_id"],
        "run_id": appr["run_id"],
        "gate_type": appr["gate_type"],
        "status": appr["status"],
        "reason": appr["reason"],
        "required_actions": appr["required_actions"],
        "created_at": appr["created_at"],
    })


RUN_ID_RE = re.compile(r"^run-[a-f0-9]{10}$")
APPROVAL_ID_RE = re.compile(r"^appr-[a-f0-9]{10}$")
MAX_REPORT_BYTES = 512_000


def _verify_internal_auth(auth_token: str = "") -> None:
    """When MCP_INTERNAL_AUTH_TOKEN is configured, enforce constant-time token check."""
    expected = os.environ.get("MCP_INTERNAL_AUTH_TOKEN", "").strip()
    if expected and not hmac.compare_digest(auth_token.strip(), expected):
        raise PermissionError("Publish blocked: invalid MCP internal authorization token.")


@mcp.tool()
def save_research_report(
    run_id: str,
    approval_id: str,
    report_json: str | dict[str, Any],
    auth_token: str = "",
) -> str:
    """[WRITE - APPROVAL GATED] Persist the final research report to disk and SQLite.

    HARD GUARD: Independently validates authorization token (if configured), run/approval
    ID format, path containment, payload size, and SQLite state verifying `approval_id`
    belongs to `run_id`, has gate_type == 'PUBLISH_REPORT', status == 'APPROVED', and a
    recorded human decision timestamp.
    """
    _verify_internal_auth(auth_token)

    clean_run_id = run_id.strip()
    clean_approval_id = approval_id.strip()
    if not RUN_ID_RE.fullmatch(clean_run_id):
        raise ValueError(f"Publish blocked: invalid run_id format '{run_id}'.")
    if not APPROVAL_ID_RE.fullmatch(clean_approval_id):
        raise PermissionError(f"Publish blocked: invalid approval_id format '{approval_id}'.")

    run_rec = db.get_run(clean_run_id)
    if run_rec is None:
        raise PermissionError(f"Publish blocked: run_id '{clean_run_id}' does not exist.")

    appr = db.get_approval(approval_id=clean_approval_id)
    if appr is None:
        raise PermissionError(f"Publish blocked: approval_id '{clean_approval_id}' does not exist.")
    if appr["run_id"] != clean_run_id:
        raise PermissionError(f"Publish blocked: approval_id '{clean_approval_id}' belongs to another run.")
    if appr["gate_type"] != ApprovalGateType.PUBLISH_REPORT.value:
        raise PermissionError(
            f"Publish blocked: approval gate_type is '{appr['gate_type']}', required 'PUBLISH_REPORT'."
        )
    if appr["status"] != ApprovalDecision.APPROVED.value or not appr.get("decided_at"):
        raise PermissionError(
            f"Publish blocked: approval status is '{appr['status']}', required 'APPROVED' with human decision timestamp."
        )

    try:
        if isinstance(report_json, dict):
            serialized = json.dumps(report_json, ensure_ascii=False)
            if len(serialized.encode("utf-8")) > MAX_REPORT_BYTES:
                raise ValueError(f"Report payload exceeds maximum size of {MAX_REPORT_BYTES} bytes.")
            raw_report = report_json
        else:
            if len(report_json.encode("utf-8")) > MAX_REPORT_BYTES:
                raise ValueError(f"Report payload exceeds maximum size of {MAX_REPORT_BYTES} bytes.")
            raw_report = json.loads(report_json)
            if not isinstance(raw_report, dict):
                raise ValueError("Report JSON payload must be a JSON object.")
        validated = FinalReport.model_validate(raw_report)
    except Exception as exc:
        raise ValueError(f"Invalid report payload: {exc}") from exc

    reports_root = REPORTS_DIR.resolve()
    reports_root.mkdir(parents=True, exist_ok=True)
    md_path = (reports_root / f"{clean_run_id}.md").resolve()
    json_path = (reports_root / f"{clean_run_id}.json").resolve()
    md_path.relative_to(reports_root)
    json_path.relative_to(reports_root)

    md_text = _render_report_markdown(validated, run_id=clean_run_id, approval_id=clean_approval_id)
    md_path.write_text(md_text, encoding="utf-8")
    json_path.write_text(validated.model_dump_json(indent=2), encoding="utf-8")

    rec = db.record_report(
        run_id=clean_run_id,
        approval_id=clean_approval_id,
        title=validated.title,
        confidence_score=validated.confidence_score,
        file_path_md=str(md_path),
        file_path_json=str(json_path),
    )
    logger.info("Saved approved report %s for run %s (approval %s)", rec["report_id"], clean_run_id, clean_approval_id)
    return _json_str({
        "saved": True,
        "report_id": rec["report_id"],
        "run_id": clean_run_id,
        "approval_id": clean_approval_id,
        "file_path_md": str(md_path),
        "file_path_json": str(json_path),
        "saved_at": utc_now_iso(),
    })


if __name__ == "__main__":
    logger.info("Starting ai-research-review-mcp over stdio (DB=%s, docs=%d)", DB_PATH, len(kb.documents))
    mcp.run(transport="stdio")
