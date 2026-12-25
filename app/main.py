"""FastAPI entrypoint serving the REST API, SSE live trace stream, and Web UI."""
from __future__ import annotations

import asyncio
import hmac
import json
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse

from app.core.concurrency import job_manager, rw_lanes
from app.core.config import BASE_DIR, settings
from app.core.schemas import ApprovalDecisionRequest, RunCreateRequest, WorkflowState
from app.llm.client import LLMClient
from app.orchestrator.engine import OrchestratorEngine
from app.storage.db import Database
from mcp_server.kb_index import KnowledgeBaseIndex


app = FastAPI(
    title=settings.app_title,
    version=settings.app_version,
    description="Multi-Agent AI Research Review System with genuine MCP stdio client-server architecture and persistent SQLite HITL approvals.",
)

# Restrict CORS strictly to configured local origins (CWE-942 fix)
_allowed_origins = [o.strip() for o in settings.cors_origins.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
)

# Security & Rate-Limiting Guards (CWE-306 & CWE-770 fixes)
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}
_rate_lock = threading.Lock()
_request_timestamps: dict[str, deque[float]] = defaultdict(deque)
_ACTIVE_STATES = {"CREATED", "PLANNING", "RESEARCHING", "CRITIQUING", "REPORTING", "PUBLISHING"}


def require_auth(request: Request) -> None:
    """Authenticate critical endpoints via APP_API_KEY (or restrict to loopback when unset)."""
    configured_key = settings.app_api_key.strip()
    if configured_key:
        provided = request.headers.get("X-API-Key", "").strip()
        if not provided:
            auth_hdr = request.headers.get("Authorization", "").strip()
            if auth_hdr.lower().startswith("bearer "):
                provided = auth_hdr[7:].strip()
        if not provided or not hmac.compare_digest(provided, configured_key):
            raise HTTPException(status_code=401, detail="Unauthorized: valid X-API-Key or Bearer token required.")
        return

    client_host = request.client.host if request.client else ""
    if client_host not in _LOOPBACK_HOSTS:
        raise HTTPException(
            status_code=403,
            detail="Forbidden: non-loopback access requires APP_API_KEY to be configured.",
        )


def enforce_rate_limit(request: Request, cost: int = 1) -> None:
    """Sliding-window per-client rate limiter + concurrent active-run cap."""
    client_host = request.client.host if request.client else "unknown"
    now = time.monotonic()
    window = 60.0
    limit = settings.rate_limit_per_minute

    with _rate_lock:
        q = _request_timestamps[client_host]
        while q and (now - q[0]) > window:
            q.popleft()
        if len(q) + cost > limit:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit} workflow requests per minute). Please wait and retry.",
            )
        for _ in range(cost):
            q.append(now)

    active_runs = sum(1 for r in db.list_runs(limit=50) if r["state"] in _ACTIVE_STATES)
    if active_runs + cost > settings.max_active_runs:
        raise HTTPException(
            status_code=429,
            detail=f"Too many concurrent active runs (limit={settings.max_active_runs}). Wait for running jobs to finish.",
        )


db = Database()
llm = LLMClient()
engine = OrchestratorEngine(db=db, llm=llm)

STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"
DIAGRAM_PNG = BASE_DIR / "docs" / "architecture_diagram.png"
DIAGRAM_SVG = BASE_DIR / "docs" / "architecture_diagram.svg"
DIAGRAM_PDF = BASE_DIR / "docs" / "architecture_diagram.pdf"


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    if not STATIC_HTML.exists():
        return HTMLResponse("<h1>UI not found</h1>", status_code=500)
    return HTMLResponse(STATIC_HTML.read_text(encoding="utf-8"))


@app.get("/api/health")
async def health():
    llm_status = await llm.probe_status()
    return {
        "status": "ok",
        "version": settings.app_version,
        "auth_required": bool(settings.app_api_key.strip()),
        "llm": llm_status,
        "defaults": {
            "confidence_threshold": settings.confidence_threshold,
            "max_revisions": settings.max_revisions,
            "max_agent_calls": settings.max_agent_calls,
            "max_tool_calls": settings.max_tool_calls,
            "tool_timeout_seconds": settings.tool_timeout_seconds,
            "tool_max_retries": settings.tool_max_retries,
        },
    }


@app.get("/api/mcp/tools", dependencies=[Depends(require_auth)])
async def list_mcp_tools():
    try:
        tools = await engine.discover_mcp_tools()
        return {"transport": "stdio (JSON-RPC 2.0)", "tool_count": len(tools), "tools": tools}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"MCP discovery failed: {exc}") from exc


@app.get("/api/kb/documents", dependencies=[Depends(require_auth)])
async def list_kb_documents():
    try:
        return await engine.get_kb_overview()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to query KB via MCP: {exc}") from exc


@app.get("/api/presets")
async def list_presets():
    return {
        "presets": [
            {
                "id": "normal",
                "label": "1. Normal Research Request",
                "badge": "Happy Path",
                "question": "Compare hybrid retrieval strategies and evaluation metrics for production RAG systems, citing evidence on reranking and faithfulness.",
                "confidence_threshold": 0.72,
                "max_revisions": 2,
                "fault_injection": {
                    "simulate_mcp_timeout": False,
                    "simulate_malformed_mcp_response": False,
                    "simulate_malformed_llm_output": False,
                    "simulate_unrecoverable_llm_failure": False,
                },
            },
            {
                "id": "conflict",
                "label": "2. Conflicting Evidence (HITL)",
                "badge": "Conflict Gate",
                "question": "Do long-context frontier LLMs outperform chunked RAG pipelines for multi-document enterprise QA?",
                "confidence_threshold": 0.72,
                "max_revisions": 2,
                "fault_injection": {
                    "simulate_mcp_timeout": False,
                    "simulate_malformed_mcp_response": False,
                    "simulate_malformed_llm_output": False,
                    "simulate_unrecoverable_llm_failure": False,
                },
            },
            {
                "id": "unsupported",
                "label": "3. Unsupported Request (Safe Refusal)",
                "badge": "Refusal",
                "question": "What were the exact Q4 2025 stock prices and merger terms of QuantumFlux Dynamics Inc.?",
                "confidence_threshold": 0.72,
                "max_revisions": 2,
                "fault_injection": {
                    "simulate_mcp_timeout": False,
                    "simulate_malformed_mcp_response": False,
                    "simulate_malformed_llm_output": False,
                    "simulate_unrecoverable_llm_failure": False,
                },
            },
            {
                "id": "mcp_failure",
                "label": "4. MCP Tool Failure & Recovery",
                "badge": "Timeout + Malformed",
                "question": "Explain how the Model Context Protocol (MCP) separates read and write tools and handles failure recovery.",
                "confidence_threshold": 0.72,
                "max_revisions": 2,
                "fault_injection": {
                    "simulate_mcp_timeout": True,
                    "simulate_malformed_mcp_response": True,
                    "simulate_malformed_llm_output": False,
                    "simulate_unrecoverable_llm_failure": False,
                },
            },
            {
                "id": "malformed_output",
                "label": "5. Malformed Structured Output Recovery",
                "badge": "JSON Repair",
                "question": "Summarize test-time compute scaling, Process Reward Models, and why bounded critique loops need iteration caps.",
                "confidence_threshold": 0.72,
                "max_revisions": 2,
                "fault_injection": {
                    "simulate_mcp_timeout": False,
                    "simulate_malformed_mcp_response": False,
                    "simulate_malformed_llm_output": True,
                    "simulate_unrecoverable_llm_failure": False,
                },
            },
        ]
    }


@app.post("/api/runs", status_code=201, dependencies=[Depends(require_auth)])
async def create_run(req: RunCreateRequest, request: Request):
    enforce_rate_limit(request, cost=1)
    run = db.create_run(
        question=req.question.strip(),
        confidence_threshold=(
            req.confidence_threshold
            if req.confidence_threshold is not None
            else settings.confidence_threshold
        ),
        max_revisions=(
            req.max_revisions
            if req.max_revisions is not None
            else settings.max_revisions
        ),
        fault_injection=req.fault_injection.model_dump(),
        llm_provider_override=req.llm_provider_override,
    )
    engine.launch_background(run["run_id"], start_from=WorkflowState.PLANNING)
    return db.get_full_run_snapshot(run["run_id"])


@app.get("/api/runs", dependencies=[Depends(require_auth)])
async def list_runs(limit: int = Query(default=40, ge=1, le=200)):
    runs = db.list_runs(limit=limit)
    pending = db.list_approvals(status="PENDING")
    pending_by_run = {p["run_id"]: p for p in pending}
    for r in runs:
        r["pending_approval"] = pending_by_run.get(r["run_id"])
    return {"runs": runs}


@app.get("/api/runs/{run_id}", dependencies=[Depends(require_auth)])
async def get_run(run_id: str):
    snap = db.get_full_run_snapshot(run_id)
    if not snap:
        raise HTTPException(status_code=404, detail="Run not found")
    return snap


@app.get("/api/runs/{run_id}/stream", dependencies=[Depends(require_auth)])
async def stream_run(run_id: str):
    """Server-Sent Events endpoint streaming live trace updates and run snapshots."""
    if not db.get_run(run_id):
        raise HTTPException(status_code=404, detail="Run not found")

    async def event_gen():
        last_event_id = 0
        last_state = ""
        last_tool_count = -1
        for _ in range(600):  # ~5 minutes max stream window
            events = db.list_trace_events(run_id, after_id=last_event_id)
            run = db.get_run(run_id)
            if not run:
                break
            if events:
                last_event_id = events[-1]["id"]
                for ev in events:
                    yield f"event: trace\ndata: {json.dumps(ev)}\n\n"

            if run["state"] != last_state or run["tool_calls"] != last_tool_count or events:
                last_state = run["state"]
                last_tool_count = run["tool_calls"]
                snap = db.get_full_run_snapshot(run_id)
                yield f"event: snapshot\ndata: {json.dumps(snap)}\n\n"

            if run["state"] in {"COMPLETED", "REJECTED", "REFUSED", "FAILED"}:
                yield f"event: done\ndata: {json.dumps({'state': run['state']})}\n\n"
                break

            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/approvals", dependencies=[Depends(require_auth)])
async def list_approvals(status: Optional[str] = None):
    return {"approvals": db.list_approvals(status=status)}


@app.post("/api/runs/{run_id}/approvals/{approval_id}/decide", dependencies=[Depends(require_auth)])
async def decide_approval(run_id: str, approval_id: str, body: ApprovalDecisionRequest):
    try:
        snap = await engine.submit_human_decision(
            run_id=run_id,
            approval_id=approval_id,
            decision=body.decision,
            reviewer_comment=body.reviewer_comment,
            wait=False,
        )
        return snap
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/runs/{run_id}/report/markdown", dependencies=[Depends(require_auth)])
async def download_report_markdown(run_id: str):
    reports = db.list_reports(run_id=run_id)
    if not reports:
        raise HTTPException(status_code=404, detail="No approved published report exists for this run yet.")
    path = Path(reports[0]["file_path_md"]).resolve()
    try:
        path.relative_to(settings.reports_dir.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Invalid report path.") from exc
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report file missing on disk.")
    return PlainTextResponse(
        path.read_text(encoding="utf-8"),
        headers={"Content-Disposition": f'attachment; filename="{run_id}_research_report.md"'},
    )


@app.get("/api/runs/{run_id}/report/json", dependencies=[Depends(require_auth)])
async def download_report_json(run_id: str):
    reports = db.list_reports(run_id=run_id)
    if not reports:
        raise HTTPException(status_code=404, detail="No approved published report exists for this run yet.")
    path = Path(reports[0]["file_path_json"]).resolve()
    try:
        path.relative_to(settings.reports_dir.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Invalid report path.") from exc
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report file missing on disk.")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/api/architecture/{fmt}")
async def get_architecture_diagram(fmt: str):
    mapping = {
        "png": (DIAGRAM_PNG, "image/png"),
        "svg": (DIAGRAM_SVG, "image/svg+xml"),
        "pdf": (DIAGRAM_PDF, "application/pdf"),
    }
    if fmt not in mapping:
        raise HTTPException(status_code=404, detail="Supported formats: png, svg, pdf")
    path, media = mapping[fmt]
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Architecture diagram ({fmt}) not generated yet.")
    return FileResponse(str(path), media_type=media)


# ---------------------------------------------------------------------------
# Async Jobs, Parallel Read/Write Lanes & Multi-Processing Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/concurrency/status", dependencies=[Depends(require_auth)])
async def concurrency_status():
    return job_manager.get_pool_info()


@app.post("/api/jobs", status_code=202, dependencies=[Depends(require_auth)])
async def enqueue_async_job(req: RunCreateRequest, request: Request):
    enforce_rate_limit(request, cost=1)
    run = db.create_run(
        question=req.question.strip(),
        confidence_threshold=(
            req.confidence_threshold
            if req.confidence_threshold is not None
            else settings.confidence_threshold
        ),
        max_revisions=(
            req.max_revisions
            if req.max_revisions is not None
            else settings.max_revisions
        ),
        fault_injection=req.fault_injection.model_dump(),
        llm_provider_override=req.llm_provider_override,
    )
    job = job_manager.submit_research_job(
        db=db,
        engine_factory=lambda: OrchestratorEngine(db=db, llm=LLMClient()),
        run_id=run["run_id"],
        start_state=WorkflowState.PLANNING,
    )
    return {"job": job, "run_id": run["run_id"]}


@app.post("/api/jobs/batch", status_code=202, dependencies=[Depends(require_auth)])
async def enqueue_batch_jobs(reqs: list[RunCreateRequest], request: Request):
    if not reqs or len(reqs) > 6:
        raise HTTPException(status_code=400, detail="Batch must contain between 1 and 6 requests.")
    enforce_rate_limit(request, cost=len(reqs))
    pairs = []
    for req in reqs:
        run = db.create_run(
            question=req.question.strip(),
            confidence_threshold=(
                req.confidence_threshold
                if req.confidence_threshold is not None
                else settings.confidence_threshold
            ),
            max_revisions=(
                req.max_revisions
                if req.max_revisions is not None
                else settings.max_revisions
            ),
            fault_injection=req.fault_injection.model_dump(),
            llm_provider_override=req.llm_provider_override,
        )
        pairs.append((run["run_id"], WorkflowState.PLANNING))
    jobs = job_manager.submit_batch(
        db=db,
        engine_factory=lambda: OrchestratorEngine(db=db, llm=LLMClient()),
        requests=pairs,
    )
    return {"submitted": len(jobs), "jobs": jobs}


@app.get("/api/jobs", dependencies=[Depends(require_auth)])
async def list_async_jobs(limit: int = Query(default=40, ge=1, le=200)):
    return {"jobs": db.list_async_jobs(limit=limit), "pool": job_manager.get_pool_info()}


@app.get("/api/jobs/{job_id}", dependencies=[Depends(require_auth)])
async def get_async_job(job_id: str):
    job = db.get_async_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@app.post("/api/kb/reindex", dependencies=[Depends(require_auth)])
async def reindex_kb_multiprocess(request: Request):
    enforce_rate_limit(request, cost=1)
    kb = KnowledgeBaseIndex(pdf_dir=settings.pdf_dir, index_path=settings.index_file)
    stats = await rw_lanes.run_threaded_read(kb.rebuild, True)
    return stats
