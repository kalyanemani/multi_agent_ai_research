"""Tests for Async Jobs, Multi-Threading, Multi-Processing, and Parallel Read/Write Lane Separation."""
from __future__ import annotations

import asyncio
import time
import pytest

from app.core.concurrency import (
    AsyncJobManager,
    ReadWriteLaneCoordinator,
    audit_claim_worker,
    run_cpu_parallel,
)
from app.core.config import settings
from app.core.schemas import WorkflowState
from app.orchestrator.engine import OrchestratorEngine
from app.storage.db import Database
from mcp_server.kb_index import KnowledgeBaseIndex


@pytest.mark.asyncio
async def test_parallel_read_lane_runs_concurrently():
    coord = ReadWriteLaneCoordinator(max_read_concurrency=5, read_thread_workers=4)
    try:
        async def slow_read(idx: int):
            await asyncio.sleep(0.15)
            return idx

        factories = [lambda i=i: slow_read(i) for i in range(5)]
        results, stats = await coord.run_parallel_reads(factories)
        assert sorted(results) == [0, 1, 2, 3, 4]
        assert stats["lane"] == "READ"
        assert stats["max_in_flight"] >= 3
        # 5 x 150ms reads in parallel should finish well below 750ms sequential time
        assert stats["wall_ms"] < 500
    finally:
        coord.shutdown()


@pytest.mark.asyncio
async def test_serialized_write_lane_enforces_mutual_exclusion():
    coord = ReadWriteLaneCoordinator()
    active = 0
    peak = 0
    try:
        async def guarded_write(idx: int):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.06)
            active -= 1
            return idx

        out = await asyncio.gather(
            coord.run_serialized_write(lambda: guarded_write(1)),
            coord.run_serialized_write(lambda: guarded_write(2)),
            coord.run_serialized_write(lambda: guarded_write(3)),
        )
        assert [r[0] for r in out] == [1, 2, 3]
        assert peak == 1  # Strictly serialized — zero overlap!
        assert all(r[1]["lane"] == "WRITE" and r[1]["mode"] == "serialized" for r in out)
    finally:
        coord.shutdown()


def test_multiprocessing_claim_audit_and_pdf_reindex(tmp_path):
    items = [
        {
            "claim_id": f"C{i}",
            "citations": [
                {
                    "doc_id": "DOC-01",
                    "section_id": "SEC-1.2",
                    "verbatim_quote": "Hybrid BM25 dense retrieval fused via RRF improves recall",
                }
            ],
            "sec_texts": {
                "DOC-01:SEC-1.2": "Hybrid BM25 and dense retrieval fused via RRF improves recall@5 significantly."
            },
        }
        for i in range(4)
    ]
    results, stats = run_cpu_parallel(audit_claim_worker, items, max_workers=2)
    assert len(results) == 4
    assert all(r["supported"] and r["citation_valid"] for r in results)
    assert stats["executor"] in ("process_pool", "thread_fallback")

    idx_out = tmp_path / "kb_index_test.json"
    kb = KnowledgeBaseIndex(pdf_dir=settings.pdf_dir, index_path=idx_out)
    rebuild_res = kb.rebuild(parallel=True)
    assert rebuild_res["document_count"] == 6
    assert rebuild_res["total_pages"] == 28
    assert rebuild_res["build_stats"]["executor"] in ("process_pool", "thread_fallback")


def test_async_job_manager_runs_multiple_jobs_in_parallel(tmp_path):
    db = Database(db_path=tmp_path / "jobs.db")
    reports_dir = tmp_path / "reports"
    mgr = AsyncJobManager(max_workers=3)
    try:
        questions = [
            "Compare hybrid retrieval strategies and evaluation metrics for production RAG systems, citing evidence on reranking and faithfulness.",
            "Do long-context frontier LLMs outperform chunked RAG pipelines for multi-document enterprise QA?",
            "What were the exact Q4 2025 stock prices and merger terms of QuantumFlux Dynamics Inc.?",
        ]
        pairs = []
        for q in questions:
            r = db.create_run(
                question=q,
                confidence_threshold=0.72,
                max_revisions=2,
                fault_injection={},
                llm_provider_override="fallback",
            )
            pairs.append((r["run_id"], WorkflowState.PLANNING))

        jobs = mgr.submit_batch(
            db=db,
            engine_factory=lambda: OrchestratorEngine(db=db, reports_dir=reports_dir),
            requests=pairs,
        )
        assert len(jobs) == 3

        # Poll SQLite until all 3 background jobs complete cleanly
        deadline = time.time() + 60.0
        while time.time() < deadline:
            cur = db.list_async_jobs(limit=10)
            if all(j["status"] in ("COMPLETED", "PAUSED_HITL", "FAILED") for j in cur):
                break
            time.sleep(0.25)

        finished = {j["run_id"]: j for j in db.list_async_jobs(limit=10)}
        states = {rid: finished[rid]["result_state"] for rid, _ in pairs}
        assert states[pairs[0][0]] == "AWAITING_APPROVAL"  # Normal -> PUBLISH_REPORT gate
        assert states[pairs[1][0]] == "AWAITING_APPROVAL"  # Conflict -> CONFLICT_EVIDENCE gate
        assert states[pairs[2][0]] == "REFUSED"            # Unsupported -> safe REFUSED

        # Verify parallel READ lane trace events were recorded on normal run
        snap0 = db.get_full_run_snapshot(pairs[0][0])
        ev_types = {e["event_type"] for e in snap0["trace_events"]}
        assert "parallel_read_batch" in ev_types
        assert "serialized_write" in ev_types
        assert "multiprocessing_audit" in ev_types
    finally:
        mgr.shutdown(wait=True)
