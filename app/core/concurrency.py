"""Unified concurrency layer: Async Jobs, Multi-Threading, Multi-Processing, and Read/Write Lane Separation.

Design:
  1. READ Lane (parallel):
     - Bounded asyncio.Semaphore + ThreadPoolExecutor (I/O-bound reads)
     - Runs multiple search_knowledge_base / get_document_section calls concurrently.
  2. WRITE Lane (serialized, separate from READs):
     - Dedicated asyncio.Lock + single-worker ThreadPoolExecutor
     - Guarantees strict ordering, zero SQLite write-lock contention, and zero duplicate approvals.
  3. CPU Process Pool (multi-processing):
     - ProcessPoolExecutor with top-level picklable workers for PDF parsing & parallel claim auditing.
     - Automatically falls back to ThreadPoolExecutor only if OS denies process spawn.
  4. AsyncJobManager:
     - Background multi-threaded async job queue backed by SQLite `async_jobs`.
     - Each job runs in its own Windows-safe ProactorEventLoop so stdio MCP subprocesses work everywhere.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import sys
import threading
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, Future
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Optional, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")
R = TypeVar("R")

DEFAULT_READ_CONCURRENCY = 6
DEFAULT_READ_THREADS = 4
DEFAULT_CPU_WORKERS = max(1, min(4, os.cpu_count() or 2))
DEFAULT_JOB_WORKERS = 3


# ---------------------------------------------------------------------------
# Top-level picklable CPU-bound workers (Windows `spawn` safe)
# ---------------------------------------------------------------------------
def audit_claim_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Verify a single claim's citations against retrieved section texts (CPU-bound, picklable)."""
    claim_id: str = payload["claim_id"]
    citations: list[dict[str, Any]] = payload["citations"]
    sec_texts: dict[str, str] = payload["sec_texts"]

    if not citations:
        return {
            "claim_id": claim_id,
            "supported": False,
            "citation_valid": False,
            "issue": "Claim has zero citations.",
            "pid": os.getpid(),
        }

    all_valid = True
    supported = False
    issues: list[str] = []

    for cit in citations:
        key = f"{cit['doc_id'].upper()}:{cit['section_id'].upper()}"
        sec_content = sec_texts.get(key)
        if not sec_content:
            all_valid = False
            issues.append(f"Citation {key} was not retrieved in this run.")
            continue
        sec_norm = re.sub(r"\s+", " ", sec_content.lower())
        q_words = [w for w in re.findall(r"[a-z0-9]{4,}", cit["verbatim_quote"].lower())]
        if not q_words:
            issues.append(f"Citation quote for {key} too short to verify.")
            continue
        uniq_q = set(q_words)
        hits = sum(1 for w in uniq_q if w in sec_norm)
        overlap = hits / max(1, len(uniq_q))
        if overlap >= 0.45:
            supported = True
        else:
            all_valid = False
            issues.append(f"Low quote-to-source overlap ({overlap:.0%}) for {key}.")

    return {
        "claim_id": claim_id,
        "supported": supported,
        "citation_valid": all_valid,
        "issue": " ".join(issues),
        "pid": os.getpid(),
    }


def parse_pdf_worker(payload: dict[str, Any]) -> dict[str, Any]:
    """Parse a single PDF file into section records in a separate OS process."""
    from pypdf import PdfReader

    pdf_path = Path(payload["pdf_path"])
    meta: dict[str, Any] = payload.get("meta") or {}
    marker_re = re.compile(r"\[(DOC-\d+)\s*\|\s*(SEC-[\d\.]+)\]")

    reader = PdfReader(str(pdf_path))
    page_count = len(reader.pages)
    doc_id = meta.get("doc_id") or pdf_path.stem.split("_")[0]
    title = meta.get("title") or pdf_path.stem.replace("_", " ")
    expected_secs = {s["section_id"]: s for s in meta.get("expected_sections", [])}

    current_sec: Optional[dict[str, Any]] = None
    doc_sections: list[dict[str, Any]] = []

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = (page.extract_text() or "").strip()
        lines = [
            ln.strip()
            for ln in raw_text.splitlines()
            if ln.strip()
            and "AI Research Knowledge Base" not in ln
            and "Multi-Agent Research Review System — Local Verifiable Corpus" not in ln
        ]
        cleaned = "\n".join(lines)
        marker = marker_re.search(cleaned)
        if marker:
            if current_sec:
                doc_sections.append(current_sec)
            sec_id = marker.group(2)
            sec_meta = expected_secs.get(sec_id, {})
            current_sec = {
                "doc_id": doc_id,
                "doc_title": title,
                "section_id": sec_id,
                "section_title": sec_meta.get("title") or f"Section {sec_id}",
                "page_start": page_idx,
                "page_end": page_idx,
                "content": cleaned,
                "key_findings": sec_meta.get("key_findings", []),
                "references": sec_meta.get("references", []),
                "stance_tags": meta.get("stance_tags", []),
                "topics": meta.get("topics", []),
            }
        elif current_sec:
            current_sec["page_end"] = page_idx
            current_sec["content"] += "\n\n" + cleaned
        else:
            current_sec = {
                "doc_id": doc_id,
                "doc_title": title,
                "section_id": f"{doc_id}-ABS",
                "section_title": "Abstract & Overview",
                "page_start": page_idx,
                "page_end": page_idx,
                "content": cleaned,
                "key_findings": [],
                "references": [],
                "stance_tags": meta.get("stance_tags", []),
                "topics": meta.get("topics", []),
            }

    if current_sec:
        doc_sections.append(current_sec)

    for s in doc_sections:
        ps, pe = s.pop("page_start"), s.pop("page_end")
        s["page_range"] = f"p.{ps}" if ps == pe else f"pp.{ps}-{pe}"

    doc_meta = {
        "doc_id": doc_id,
        "title": title,
        "authors": meta.get("authors", "Unknown"),
        "year": int(meta.get("year", 2024)),
        "page_count": page_count,
        "topics": meta.get("topics", []),
        "stance_tags": meta.get("stance_tags", []),
        "section_count": len(doc_sections),
        "source_file": pdf_path.name,
    }
    return {"document": doc_meta, "sections": doc_sections, "pid": os.getpid()}


# ---------------------------------------------------------------------------
# Multi-Processing Helper (safe on Windows spawn & restricted sandboxes)
# ---------------------------------------------------------------------------
def run_cpu_parallel(
    worker_fn: Callable[[Any], R],
    items: list[Any],
    max_workers: Optional[int] = None,
) -> tuple[list[R], dict[str, Any]]:
    """Run CPU-bound tasks across OS processes; falls back to threads if spawn is unavailable."""
    if not items:
        return [], {"executor": "none", "workers": 0, "items": 0, "wall_ms": 0, "distinct_pids": 0}

    workers = max(1, min(max_workers or DEFAULT_CPU_WORKERS, len(items)))
    t0 = time.perf_counter()
    executor_used = "process_pool"
    results: list[R] = []

    if workers == 1:
        executor_used = "inline"
        results = [worker_fn(x) for x in items]
    else:
        try:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(worker_fn, items))
        except Exception as exc:
            logger.warning("ProcessPoolExecutor unavailable (%s); falling back to ThreadPoolExecutor", exc)
            executor_used = "thread_fallback"
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="cpu-fallback") as pool:
                results = list(pool.map(worker_fn, items))

    wall_ms = int((time.perf_counter() - t0) * 1000)
    distinct_pids = len({r.get("pid") for r in results if isinstance(r, dict) and r.get("pid") is not None})
    return results, {
        "executor": executor_used,
        "workers": workers,
        "items": len(items),
        "wall_ms": wall_ms,
        "distinct_pids": distinct_pids,
    }


# ---------------------------------------------------------------------------
# Read/Write Lane Separation Coordinator
# ---------------------------------------------------------------------------
class ReadWriteLaneCoordinator:
    """Separates high-concurrency READ operations from strictly serialized WRITE operations."""

    def __init__(
        self,
        *,
        max_read_concurrency: int = DEFAULT_READ_CONCURRENCY,
        read_thread_workers: int = DEFAULT_READ_THREADS,
    ):
        self.max_read_concurrency = max_read_concurrency
        self.read_thread_workers = read_thread_workers
        self._read_pool = ThreadPoolExecutor(
            max_workers=read_thread_workers,
            thread_name_prefix="read-lane",
        )
        # Strictly 1 writer thread guarantees serialized disk/DB writes across threads
        self._write_pool = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="write-lane",
        )
        self._write_thread_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._active_reads = 0
        self._peak_reads = 0
        self._total_reads = 0
        self._total_writes = 0
        self._parallel_read_batches = 0

    def get_stats(self) -> dict[str, Any]:
        with self._metrics_lock:
            return {
                "max_read_concurrency": self.max_read_concurrency,
                "read_thread_workers": self.read_thread_workers,
                "write_thread_workers": 1,
                "cpu_process_workers": DEFAULT_CPU_WORKERS,
                "active_reads": self._active_reads,
                "peak_concurrent_reads": self._peak_reads,
                "total_reads": self._total_reads,
                "parallel_read_batches": self._parallel_read_batches,
                "total_serialized_writes": self._total_writes,
            }

    async def run_parallel_reads(
        self,
        coro_factories: list[Callable[[], Awaitable[T]]],
    ) -> tuple[list[T | BaseException], dict[str, Any]]:
        """Execute async READ coroutines concurrently behind a bounded semaphore."""
        if not coro_factories:
            return [], {"count": 0, "wall_ms": 0, "max_in_flight": 0, "lane": "READ"}

        sem = asyncio.Semaphore(self.max_read_concurrency)
        local_lock = threading.Lock()
        in_flight = 0
        max_in_flight = 0
        t0 = time.perf_counter()

        async def _guarded(factory: Callable[[], Awaitable[T]]) -> T:
            nonlocal in_flight, max_in_flight
            async with sem:
                with local_lock:
                    in_flight += 1
                    if in_flight > max_in_flight:
                        max_in_flight = in_flight
                with self._metrics_lock:
                    self._active_reads += 1
                    if self._active_reads > self._peak_reads:
                        self._peak_reads = self._active_reads
                    self._total_reads += 1
                try:
                    return await factory()
                finally:
                    with local_lock:
                        in_flight -= 1
                    with self._metrics_lock:
                        self._active_reads = max(0, self._active_reads - 1)

        results = await asyncio.gather(
            *(_guarded(f) for f in coro_factories),
            return_exceptions=True,
        )
        wall_ms = int((time.perf_counter() - t0) * 1000)
        with self._metrics_lock:
            self._parallel_read_batches += 1

        return results, {
            "lane": "READ",
            "mode": "parallel",
            "count": len(coro_factories),
            "max_in_flight": max_in_flight,
            "wall_ms": wall_ms,
        }

    async def run_threaded_read(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Run a blocking READ function on the dedicated multi-threaded READ pool."""
        loop = asyncio.get_running_loop()
        with self._metrics_lock:
            self._active_reads += 1
            if self._active_reads > self._peak_reads:
                self._peak_reads = self._active_reads
            self._total_reads += 1
        try:
            return await loop.run_in_executor(self._read_pool, lambda: fn(*args, **kwargs))
        finally:
            with self._metrics_lock:
                self._active_reads = max(0, self._active_reads - 1)

    async def run_serialized_write(
        self,
        coro_factory: Callable[[], Awaitable[T]],
    ) -> tuple[T, dict[str, Any]]:
        """Execute an async WRITE operation strictly serialized via the WRITE lane lock."""
        t_wait = time.perf_counter()
        # Use a threading lock so serialization holds even across separate event loops (multi-job threads)
        acquired = False
        while not acquired:
            acquired = self._write_thread_lock.acquire(blocking=False)
            if not acquired:
                await asyncio.sleep(0.01)
        wait_ms = int((time.perf_counter() - t_wait) * 1000)
        t_exec = time.perf_counter()
        try:
            result = await coro_factory()
            exec_ms = int((time.perf_counter() - t_exec) * 1000)
            with self._metrics_lock:
                self._total_writes += 1
            return result, {
                "lane": "WRITE",
                "mode": "serialized",
                "wait_ms": wait_ms,
                "exec_ms": exec_ms,
            }
        finally:
            self._write_thread_lock.release()

    def run_serialized_write_sync(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Run a blocking WRITE function on the dedicated single-worker WRITE pool."""
        with self._metrics_lock:
            self._total_writes += 1
        future: Future[T] = self._write_pool.submit(fn, *args, **kwargs)
        return future.result()

    def shutdown(self) -> None:
        self._read_pool.shutdown(wait=False)
        self._write_pool.shutdown(wait=False)


# Global shared coordinator instance (process-wide)
rw_lanes = ReadWriteLaneCoordinator()


# ---------------------------------------------------------------------------
# Windows-safe coroutine runner (used by background job threads)
# ---------------------------------------------------------------------------
def run_coro_in_new_loop(coro: Awaitable[T]) -> T:
    """Execute an async coroutine on a fresh loop (ProactorEventLoop on Windows for stdio MCP)."""
    if sys.platform == "win32":
        loop = asyncio.ProactorEventLoop()
        asyncio.set_event_loop(loop)
        try:
            return loop.run_until_complete(coro)
        finally:
            try:
                loop.run_until_complete(loop.shutdown_asyncgens())
            except Exception:
                pass
            loop.close()
    return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Multi-Threaded Async Job Queue (persisted in SQLite `async_jobs`)
# ---------------------------------------------------------------------------
class AsyncJobManager:
    """Submits and tracks multiple concurrent research review jobs on background worker threads."""

    def __init__(self, max_workers: int = DEFAULT_JOB_WORKERS):
        self.max_workers = max_workers
        self._pool = ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="async-job",
        )
        self._futures: dict[str, Future[Any]] = {}
        self._lock = threading.Lock()

    def submit_research_job(
        self,
        *,
        db: Any,
        engine_factory: Callable[[], Any],
        run_id: str,
        start_state: Any,
        job_type: str = "research_review",
    ) -> dict[str, Any]:
        """Enqueue a workflow execution job asynchronously and return immediately."""
        job = db.create_async_job(run_id=run_id, job_type=job_type)
        job_id = job["job_id"]

        def _worker() -> dict[str, Any]:
            worker_name = threading.current_thread().name
            db.mark_async_job_running(job_id, worker_name=worker_name)
            try:
                eng = engine_factory()
                snap = run_coro_in_new_loop(eng.execute(run_id, start_from=start_state))
                final_state = snap.get("state", "UNKNOWN")
                job_status = (
                    "PAUSED_HITL"
                    if final_state == "AWAITING_APPROVAL"
                    else ("FAILED" if final_state == "FAILED" else "COMPLETED")
                )
                db.finish_async_job(job_id, status=job_status, result_state=final_state)
                return snap
            except Exception as exc:
                msg = str(exc).strip() or type(exc).__name__
                db.finish_async_job(job_id, status="FAILED", result_state="FAILED", error_message=msg)
                raise

        fut = self._pool.submit(_worker)
        with self._lock:
            self._futures[job_id] = fut
        return db.get_async_job(job_id)

    def submit_batch(
        self,
        *,
        db: Any,
        engine_factory: Callable[[], Any],
        requests: list[tuple[str, Any]],
    ) -> list[dict[str, Any]]:
        """Submit multiple independent research runs in parallel onto the worker thread pool."""
        return [
            self.submit_research_job(
                db=db,
                engine_factory=engine_factory,
                run_id=rid,
                start_state=st_state,
            )
            for rid, st_state in requests
        ]

    def get_pool_info(self) -> dict[str, Any]:
        with self._lock:
            active = sum(1 for f in self._futures.values() if not f.done())
            completed = sum(1 for f in self._futures.values() if f.done())
        return {
            "max_job_workers": self.max_workers,
            "active_jobs_in_memory": active,
            "completed_jobs_in_memory": completed,
            "rw_lanes": rw_lanes.get_stats(),
        }

    def shutdown(self, wait: bool = False) -> None:
        self._pool.shutdown(wait=wait)


job_manager = AsyncJobManager()
