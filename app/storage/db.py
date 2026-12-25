"""SQLite persistence layer for workflow state, traces, tool calls, HITL approvals, and reports."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from app.core.config import settings
from app.core.schemas import (
    ApprovalDecision,
    ApprovalGateType,
    WorkflowState,
    utc_now_iso,
)


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    question TEXT NOT NULL,
    state TEXT NOT NULL,
    confidence_threshold REAL NOT NULL,
    max_revisions INTEGER NOT NULL,
    revision_count INTEGER NOT NULL DEFAULT 0,
    human_change_rounds INTEGER NOT NULL DEFAULT 0,
    agent_calls INTEGER NOT NULL DEFAULT 0,
    tool_calls INTEGER NOT NULL DEFAULT 0,
    elapsed_ms INTEGER NOT NULL DEFAULT 0,
    llm_provider_override TEXT,
    llm_providers_used_json TEXT NOT NULL DEFAULT '[]',
    fault_injection_json TEXT NOT NULL DEFAULT '{}',
    fault_state_json TEXT NOT NULL DEFAULT '{}',
    plan_json TEXT,
    findings_json TEXT,
    critic_json TEXT,
    report_json TEXT,
    pending_approval_id TEXT,
    reviewer_feedback_history_json TEXT NOT NULL DEFAULT '[]',
    refusal_reason TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS state_transitions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    from_state TEXT NOT NULL,
    to_state TEXT NOT NULL,
    actor TEXT NOT NULL,
    reason TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    access_mode TEXT NOT NULL,
    arguments_json TEXT NOT NULL,
    status TEXT NOT NULL,
    attempt INTEGER NOT NULL DEFAULT 1,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    result_preview TEXT,
    error_message TEXT,
    timestamp TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS approval_requests (
    approval_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    gate_type TEXT NOT NULL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL,
    summary TEXT NOT NULL,
    required_actions_json TEXT NOT NULL,
    evidence_snapshot_json TEXT NOT NULL,
    reviewer_comment TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    approval_id TEXT NOT NULL,
    title TEXT NOT NULL,
    confidence_score REAL NOT NULL,
    file_path_md TEXT NOT NULL,
    file_path_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE,
    FOREIGN KEY (approval_id) REFERENCES approval_requests(approval_id)
);

CREATE TABLE IF NOT EXISTS trace_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    level TEXT NOT NULL DEFAULT 'info',
    actor TEXT NOT NULL,
    message TEXT NOT NULL,
    payload_json TEXT NOT NULL DEFAULT '{}',
    timestamp TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS async_jobs (
    job_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    job_type TEXT NOT NULL DEFAULT 'research_review',
    status TEXT NOT NULL,
    worker_thread TEXT,
    result_state TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_transitions_run ON state_transitions(run_id, id);
CREATE INDEX IF NOT EXISTS idx_tools_run ON tool_calls(run_id, id);
CREATE INDEX IF NOT EXISTS idx_approvals_run ON approval_requests(run_id, created_at);
CREATE INDEX IF NOT EXISTS idx_trace_run ON trace_events(run_id, id);
CREATE INDEX IF NOT EXISTS idx_jobs_created ON async_jobs(created_at DESC);
"""


class Database:
    """Thread-safe SQLite store shared by orchestrator and MCP server."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else settings.db_file
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=10000;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._lock, self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------
    def create_run(
        self,
        question: str,
        confidence_threshold: float,
        max_revisions: int,
        fault_injection: dict[str, Any],
        llm_provider_override: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> dict[str, Any]:
        rid = run_id or f"run-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, question, state, confidence_threshold, max_revisions,
                    llm_provider_override, fault_injection_json, fault_state_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    question,
                    WorkflowState.CREATED.value,
                    confidence_threshold,
                    max_revisions,
                    llm_provider_override,
                    json.dumps(fault_injection),
                    json.dumps({}),
                    now,
                    now,
                ),
            )
            conn.execute(
                """
                INSERT INTO trace_events (run_id, event_type, level, actor, message, payload_json, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    "run_created",
                    "info",
                    "system",
                    f"Created research review run for question: {question[:140]}",
                    json.dumps({"confidence_threshold": confidence_threshold, "max_revisions": max_revisions}),
                    now,
                ),
            )
        return self.get_run(rid)  # type: ignore[return-value]

    def _deserialize_run(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["llm_providers_used"] = json.loads(d.pop("llm_providers_used_json") or "[]")
        d["fault_injection"] = json.loads(d.pop("fault_injection_json") or "{}")
        d["fault_state"] = json.loads(d.pop("fault_state_json") or "{}")
        d["plan"] = json.loads(d.pop("plan_json")) if d.get("plan_json") else None
        if "plan_json" in d:
            d.pop("plan_json")
        d["findings"] = json.loads(d.pop("findings_json")) if d.get("findings_json") else None
        if "findings_json" in d:
            d.pop("findings_json")
        d["critic"] = json.loads(d.pop("critic_json")) if d.get("critic_json") else None
        if "critic_json" in d:
            d.pop("critic_json")
        d["report"] = json.loads(d.pop("report_json")) if d.get("report_json") else None
        if "report_json" in d:
            d.pop("report_json")
        d["reviewer_feedback_history"] = json.loads(d.pop("reviewer_feedback_history_json") or "[]")
        return d

    def get_run(self, run_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return self._deserialize_run(row) if row else None

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [self._deserialize_run(r) for r in rows]

    def update_run_fields(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        json_map = {
            "llm_providers_used": "llm_providers_used_json",
            "fault_injection": "fault_injection_json",
            "fault_state": "fault_state_json",
            "plan": "plan_json",
            "findings": "findings_json",
            "critic": "critic_json",
            "report": "report_json",
            "reviewer_feedback_history": "reviewer_feedback_history_json",
        }
        columns: list[str] = []
        values: list[Any] = []
        for k, v in fields.items():
            if k in json_map:
                columns.append(f"{json_map[k]} = ?")
                values.append(json.dumps(v) if v is not None else None)
            else:
                columns.append(f"{k} = ?")
                values.append(v)
        columns.append("updated_at = ?")
        values.append(utc_now_iso())
        values.append(run_id)
        with self._lock, self.connect() as conn:
            conn.execute(f"UPDATE runs SET {', '.join(columns)} WHERE run_id = ?", values)

    def increment_counter(self, run_id: str, field: str, delta: int = 1) -> int:
        allowed = {"agent_calls", "tool_calls", "revision_count", "human_change_rounds"}
        if field not in allowed:
            raise ValueError(f"Invalid counter field: {field}")
        with self._lock, self.connect() as conn:
            conn.execute(
                f"UPDATE runs SET {field} = {field} + ?, updated_at = ? WHERE run_id = ?",
                (delta, utc_now_iso(), run_id),
            )
            row = conn.execute(f"SELECT {field} FROM runs WHERE run_id = ?", (run_id,)).fetchone()
            return int(row[0]) if row else 0

    def add_elapsed_ms(self, run_id: str, ms: int) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                "UPDATE runs SET elapsed_ms = elapsed_ms + ?, updated_at = ? WHERE run_id = ?",
                (max(0, int(ms)), utc_now_iso(), run_id),
            )

    def record_llm_provider(self, run_id: str, provider_label: str) -> None:
        run = self.get_run(run_id)
        if not run:
            return
        used = list(run.get("llm_providers_used") or [])
        if provider_label not in used:
            used.append(provider_label)
            self.update_run_fields(run_id, llm_providers_used=used)

    # ------------------------------------------------------------------
    # State transitions & trace events
    # ------------------------------------------------------------------
    def record_transition(
        self,
        run_id: str,
        from_state: str,
        to_state: str,
        actor: str,
        reason: str,
    ) -> None:
        now = utc_now_iso()
        completed_at = now if to_state in {"COMPLETED", "REJECTED", "REFUSED", "FAILED"} else None
        with self._lock, self.connect() as conn:
            conn.execute(
                "UPDATE runs SET state = ?, updated_at = ?, completed_at = COALESCE(?, completed_at) WHERE run_id = ?",
                (to_state, now, completed_at, run_id),
            )
            conn.execute(
                """
                INSERT INTO state_transitions (run_id, from_state, to_state, actor, reason, timestamp)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (run_id, from_state, to_state, actor, reason, now),
            )
            conn.execute(
                """
                INSERT INTO trace_events (run_id, event_type, level, actor, message, payload_json, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    "state_transition",
                    "info",
                    actor,
                    f"{from_state} -> {to_state}: {reason}",
                    json.dumps({"from": from_state, "to": to_state, "reason": reason}),
                    now,
                ),
            )

    def add_trace(
        self,
        run_id: str,
        event_type: str,
        actor: str,
        message: str,
        level: str = "info",
        payload: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self._lock, self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trace_events (run_id, event_type, level, actor, message, payload_json, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, event_type, level, actor, message, json.dumps(payload or {}), now),
            )
            event_id = cur.lastrowid
        return {
            "id": event_id,
            "run_id": run_id,
            "event_type": event_type,
            "level": level,
            "actor": actor,
            "message": message,
            "payload": payload or {},
            "timestamp": now,
        }

    def list_trace_events(self, run_id: str, after_id: int = 0) -> list[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM trace_events WHERE run_id = ? AND id > ? ORDER BY id ASC",
                (run_id, after_id),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json") or "{}")
                out.append(d)
            return out

    def list_transitions(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM state_transitions WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Tool calls
    # ------------------------------------------------------------------
    def record_tool_call(
        self,
        run_id: str,
        agent_name: str,
        tool_name: str,
        access_mode: str,
        arguments: dict[str, Any],
        status: str,
        attempt: int,
        latency_ms: int,
        result_preview: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> int:
        now = utc_now_iso()
        with self._lock, self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO tool_calls (
                    run_id, agent_name, tool_name, access_mode, arguments_json,
                    status, attempt, latency_ms, result_preview, error_message, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    agent_name,
                    tool_name,
                    access_mode,
                    json.dumps(arguments),
                    status,
                    attempt,
                    latency_ms,
                    (result_preview[:2500] if result_preview else None),
                    error_message,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_tool_calls(self, run_id: str) -> list[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tool_calls WHERE run_id = ? ORDER BY id ASC",
                (run_id,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["arguments"] = json.loads(d.pop("arguments_json") or "{}")
                out.append(d)
            return out

    # ------------------------------------------------------------------
    # Approvals (HITL) — also read/written by the MCP server!
    # ------------------------------------------------------------------
    def create_approval_request(
        self,
        run_id: str,
        gate_type: str,
        reason: str,
        summary: str,
        required_actions: Optional[list[str]] = None,
        evidence_snapshot: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        aid = f"appr-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        actions = required_actions or ["APPROVED", "CHANGES_REQUESTED", "REJECTED"]
        snapshot = evidence_snapshot or {}
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO approval_requests (
                    approval_id, run_id, gate_type, status, reason, summary,
                    required_actions_json, evidence_snapshot_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    run_id,
                    gate_type,
                    ApprovalDecision.PENDING.value,
                    reason,
                    summary,
                    json.dumps(actions),
                    json.dumps(snapshot),
                    now,
                ),
            )
            conn.execute(
                "UPDATE runs SET pending_approval_id = ?, updated_at = ? WHERE run_id = ?",
                (aid, now, run_id),
            )
        return self.get_approval(aid)  # type: ignore[return-value]

    def _deserialize_approval(self, row: sqlite3.Row) -> dict[str, Any]:
        d = dict(row)
        d["required_actions"] = json.loads(d.pop("required_actions_json") or "[]")
        d["evidence_snapshot"] = json.loads(d.pop("evidence_snapshot_json") or "{}")
        return d

    def get_approval(self, approval_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM approval_requests WHERE approval_id = ?", (approval_id,)
            ).fetchone()
            return self._deserialize_approval(row) if row else None

    def list_approvals(self, run_id: Optional[str] = None, status: Optional[str] = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM approval_requests"
        clauses = []
        params: list[Any] = []
        if run_id:
            clauses.append("run_id = ?")
            params.append(run_id)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC"
        with self._lock, self.connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._deserialize_approval(r) for r in rows]

    def decide_approval(
        self, approval_id: str, decision: str, reviewer_comment: str = ""
    ) -> Optional[dict[str, Any]]:
        now = utc_now_iso()
        with self._lock, self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM approval_requests WHERE approval_id = ?", (approval_id,)
            ).fetchone()
            if not row:
                return None
            if row["status"] != ApprovalDecision.PENDING.value:
                raise ValueError(f"Approval {approval_id} already decided: {row['status']}")
            conn.execute(
                """
                UPDATE approval_requests
                SET status = ?, reviewer_comment = ?, decided_at = ?
                WHERE approval_id = ?
                """,
                (decision, reviewer_comment, now, approval_id),
            )
            conn.execute(
                "UPDATE runs SET pending_approval_id = NULL, updated_at = ? WHERE run_id = ?",
                (now, row["run_id"]),
            )
        return self.get_approval(approval_id)

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------
    def record_report(
        self,
        run_id: str,
        approval_id: str,
        title: str,
        confidence_score: float,
        file_path_md: str,
        file_path_json: str,
    ) -> dict[str, Any]:
        report_id = f"rep-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO reports (
                    report_id, run_id, approval_id, title, confidence_score,
                    file_path_md, file_path_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (report_id, run_id, approval_id, title, confidence_score, file_path_md, file_path_json, now),
            )
        return {
            "report_id": report_id,
            "run_id": run_id,
            "approval_id": approval_id,
            "title": title,
            "confidence_score": confidence_score,
            "file_path_md": file_path_md,
            "file_path_json": file_path_json,
            "created_at": now,
        }

    def list_reports(self, run_id: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            if run_id:
                rows = conn.execute(
                    "SELECT * FROM reports WHERE run_id = ? ORDER BY created_at DESC", (run_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM reports ORDER BY created_at DESC").fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Async Jobs (Multi-threaded background job tracking)
    # ------------------------------------------------------------------
    def create_async_job(self, run_id: str, job_type: str = "research_review") -> dict[str, Any]:
        job_id = f"job-{uuid.uuid4().hex[:10]}"
        now = utc_now_iso()
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                INSERT INTO async_jobs (job_id, run_id, job_type, status, created_at)
                VALUES (?, ?, ?, 'QUEUED', ?)
                """,
                (job_id, run_id, job_type, now),
            )
        return self.get_async_job(job_id)  # type: ignore[return-value]

    def mark_async_job_running(self, job_id: str, worker_name: str) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                UPDATE async_jobs
                SET status = 'RUNNING', worker_thread = ?, started_at = ?
                WHERE job_id = ?
                """,
                (worker_name, utc_now_iso(), job_id),
            )

    def finish_async_job(
        self,
        job_id: str,
        status: str,
        result_state: Optional[str] = None,
        error_message: Optional[str] = None,
    ) -> None:
        with self._lock, self.connect() as conn:
            conn.execute(
                """
                UPDATE async_jobs
                SET status = ?, result_state = ?, error_message = ?, finished_at = ?
                WHERE job_id = ?
                """,
                (status, result_state, error_message, utc_now_iso(), job_id),
            )

    def get_async_job(self, job_id: str) -> Optional[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            row = conn.execute("SELECT * FROM async_jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row else None

    def list_async_jobs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock, self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM async_jobs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def get_full_run_snapshot(self, run_id: str) -> Optional[dict[str, Any]]:
        run = self.get_run(run_id)
        if not run:
            return None
        run["transitions"] = self.list_transitions(run_id)
        run["tool_calls_log"] = self.list_tool_calls(run_id)
        run["approvals"] = self.list_approvals(run_id=run_id)
        run["reports"] = self.list_reports(run_id=run_id)
        run["trace_events"] = self.list_trace_events(run_id)
        return run
