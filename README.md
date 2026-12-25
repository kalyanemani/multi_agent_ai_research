# Multi-Agent AI Research Review System with MCP

An end-to-end **zero-cost Multi-Agent AI Research Review System** built with a compiled **LangGraph `StateGraph`** orchestrator, a **genuine stdio JSON-RPC 2.0 Model Context Protocol (MCP) server/client** (`mcp==1.6.0`), **true Hybrid RAG** (**ChromaDB + local Ollama `bge-m3` + Okapi BM25 + RRF `k=60`**) over a **6-document / 28-page local PDF knowledge base**, **persistent SQLite human-in-the-loop (HITL) approvals** that survive restarts, and a **dark-teal & white Streamlit UI** launched with a single command.

![Architecture Diagram](docs/architecture_diagram.png)

> Vector & printable copies: [`docs/architecture_diagram.svg`](docs/architecture_diagram.svg) | [`docs/architecture_diagram.pdf`](docs/architecture_diagram.pdf)

---

## Key Features

- **Genuine Multi-Agent Orchestration (`LangGraph` `StateGraph`)** — Built with **LangGraph `0.4.5`** (`langgraph.graph.StateGraph`) with typed `ResearchGraphState`, conditional routing edges, `recursion_limit=24` loop guard, and strict FSM transition enforcement (`ALLOWED_TRANSITIONS`). Four independent agents with distinct system prompts and Pydantic v2 output schemas:
  - **Planner Agent** (`PLANNING`) — Checks scope against the local KB, decomposes the request into 1–3 concise sub-tasks, selects read-only MCP tools, defines completion criteria, and flags risks.
  - **Research Agent** (`RESEARCHING`) — Invokes **read-only MCP tools only** (`search_knowledge_base`, `get_document_section`), records verbatim quotes with `doc_id`, `section_id`, and `page_range`, detects opposing stances, and explicitly logs missing information.
  - **Critic Agent** (`CRITIQUING`) — Audits every claim against the actual retrieved PDF section text, detects contradictions (`CONFLICT_ESCALATE`) and unsupported claims (`REVISE` / `REFUSE_UNSUPPORTED`), and computes calibrated confidence.
  - **Report Agent** (`REPORTING`) — Drafts a structured research brief with inline citations, confidence score/label, evidence comparison table, caveats, and unresolved questions **only after Critic passes (or a human approves escalation)**. It cannot publish directly.
- **Real MCP Client–Server Communication (Not Renamed Functions)** — `mcp_server/server.py` runs as an isolated subprocess communicating over **stdio JSON-RPC 2.0** via the official `mcp` SDK (`FastMCP` + `ClientSession` + `stdio_client`). The orchestrator dynamically discovers tools and their JSON Schemas via `session.list_tools()` and invokes them via `session.call_tool()`.
  - **Read-Only Tools:** `list_knowledge_base_documents`, `search_knowledge_base`, `get_document_section`, `get_approval_status`
  - **Write Tools:** `request_human_approval`, `save_research_report` (**hard approval-gated inside the MCP server itself** — verifies a matching `APPROVED` `PUBLISH_REPORT` record in SQLite before writing any report!)
- **Persistent Human-in-the-Loop (HITL) Approvals** — Stored in SQLite (WAL mode: `data/research_review.db`). Triggers automatically on:
  1. Conflicting evidence across KB documents (`CONFLICT_EVIDENCE`)
  2. Evidence confidence below configurable threshold (`LOW_CONFIDENCE`, default `0.72`)
  3. Maximum revision cycles reached (`MAX_REVISIONS`, default `2`)
  4. **Mandatory pre-publish approval** (`PUBLISH_REPORT`) — no report can ever be saved without explicit human approval
  - Supports **Approve**, **Request Changes**, **Reject**, and **Resume from Paused State** even after killing and restarting Streamlit or FastAPI.
- **Reliability, Failure Recovery & Loop Guards** — Async per-call timeouts, exponential backoff retries, malformed MCP response rejection + retry, Pydantic JSON-repair retries on malformed LLM outputs, strict `ALLOWED_TRANSITIONS`, and hard budgets (`max_revisions=2`, `max_agent_calls=16`, `max_tool_calls=28`, `max_human_change_rounds=3`).
- **Zero-Cost LLM Stack** — Priority order (configurable live from the Streamlit sidebar!):
  1. **Local Ollama** (`qwen2.5:3b` default; auto-detects all pulled local models such as `llama3.1:8b`, `llama3.2:latest`, `gemma2:2b`, `Qwen3:1.7B`, `qwen2.5-coder:7b`)
  2. **Groq Free Tier** (`openai/gpt-oss-20b` default; auto-detects active chat models like `openai/gpt-oss-120b` and `qwen/qwen3.8-27b` when `GROQ_API_KEY` is set)
  3. **Deterministic Grounded Fallback Engine** (zero-cost offline fallback when no LLM daemon/key is active; transparently labeled in UI & execution trace as `fallback:deterministic-grounded-v1`).
- **Single-Command Functional UI (Streamlit Primary + Optional FastAPI)** — Launch with **`streamlit run streamlit_app.py`** (or optionally `uvicorn app.main:app`). Both share the exact same FSM orchestrator, genuine stdio MCP server, SQLite database, and agents!

- **True Hybrid RAG (ChromaDB + Ollama `bge-m3` + Okapi BM25 + RRF `k=60`)** — Implemented in [`mcp_server/kb_index.py`](mcp_server/kb_index.py):
  - **Dense Vector Search:** Persistent local **ChromaDB** (`knowledge_base/chroma_db/`, HNSW cosine index) storing **1024-dim `bge-m3` embeddings** from local Ollama (zero paid APIs).
  - **Sparse Lexical Search:** **Okapi BM25** (`k1=1.5`, `b=0.75`) with field boosting and exact phrase matching.
  - **Rank Fusion:** Merges both rankings via **Reciprocal Rank Fusion (`RRF`, `k=60`)** and exposes `bm25_score`, `dense_score`, `rrf_score`, and `retrieval_mode` per hit.
  - **Graceful Offline Fallback:** Automatically falls back to `bm25_fallback` if Ollama `bge-m3` isn't running — zero crashes.
- **Async Jobs, Multi-Threading, Multi-Processing & Read/Write Lane Separation** — Implemented in [`app/core/concurrency.py`](app/core/concurrency.py):
  - **Parallel READ Lane (`asyncio.Semaphore` + `ThreadPoolExecutor`):** Fires all `search_knowledge_base` and all `get_document_section` MCP calls concurrently via `asyncio.gather`.
  - **Serialized WRITE Lane (`threading.Lock` + single-worker `ThreadPoolExecutor`):** Strictly serializes `request_human_approval` and `save_research_report` separate from READs to eliminate SQLite write-lock contention and duplicate approvals.
  - **Multi-Processing (`ProcessPoolExecutor`):** Parses PDFs across OS processes during KB rebuild (`mcp_server/kb_index.py`) and audits claims in parallel (`app/agents/critic.py`) with automatic thread fallback if spawn is restricted.
  - **Async Job Queue (`AsyncJobManager` + SQLite `async_jobs`):** Enqueue single or batch research jobs concurrently on background threads via the optional FastAPI API (`POST /api/jobs`, `POST /api/jobs/batch`, `GET /api/jobs`, `POST /api/kb/reindex`, `GET /api/concurrency/status`).

---

## Architecture Flow (Mermaid)

```mermaid
flowchart LR
    UI["Streamlit UI (Primary)\n(Dark Teal & White)"] <--> ORCH["LangGraph StateGraph\n(recursion_limit=24 + FSM Guards)"]
    API["Optional FastAPI + SSE\napp/main.py"] <--> ORCH

    subgraph AGENTS["Multi-Agent Pipeline"]
      P["planner_step\n(PlanOutput)"] --> R["research_step\n(Parallel READ Lane)"]
      R --> C["critic_step\n(MP Claim Audit)"]
      C -->|PASS| REP["report_step\n(Draft Only)"]
      C -.->|"REVISE (<= max)"| R
    end

    ORCH --> AGENTS
    P -.->|"out_of_scope"| REF["refuse_step (REFUSED)"]
    C -->|"Conflict / LowConf / MaxRev"| HITL["hitl_gate\n(SQLite Persistent)"]
    REP -->|"Mandatory PUBLISH_REPORT"| HITL
    HITL -->|APPROVED| PUB["publish_step -> COMPLETED"]
    HITL -.->|CHANGES_REQUESTED| R
    HITL -.->|REJECTED| REJ["REJECTED"]

    ORCH <-->|"JSON-RPC 2.0\nstdio subprocess"| MCP["Standalone MCP Server\nmcp_server/server.py"]
    MCP --> PDF["6 PDFs (28 pp)\nChromaDB (bge-m3) + BM25 + RRF"]
    MCP --> DB["SQLite (WAL Mode)\nRuns, Approvals, Jobs, Trace"]
    MCP --> OUT["outputs/reports/\n(.md & .json)"]
```

---

## Quick Start (Single Command)

No API key is committed to this repository. Anyone who clones the repo can run it at **zero cost** using **any of the 3 options below**:

### Step 1 — Clone, Create Environment & Install Dependencies
```bash
git clone https://github.com/kalyanemani/multi_agent_ai_research.git
cd multi_agent_ai_research

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Step 2 — Choose Your Zero-Cost LLM & Retrieval Mode

#### Option A: 100% Local with Ollama + `bge-m3` Hybrid RAG *(No API Key Needed)*
1. Install [Ollama](https://ollama.com/) and verify it is running (`ollama --version`).
2. Pull the exact tested local models *(note: `bge-m3` is an Ollama model, **not** a pip package)*:
   ```bash
   ollama pull qwen2.5:3b   # 3.1B Q4_K_M local chat/agent LLM
   ollama pull bge-m3       # 566.7M F16 GGUF, 1024-dim dense embeddings (for ChromaDB)
   ```
3. Verify both models are present:
   ```bash
   ollama list
   ```
4. Build the persistent **ChromaDB** vector index (`knowledge_base/chroma_db/`) from the 6 PDFs:
   ```bash
   python -c "from app.core.config import settings; from mcp_server.kb_index import KnowledgeBaseIndex; print(KnowledgeBaseIndex(settings.pdf_dir, settings.index_file, settings.chroma_dir).build_chroma_vectors())"
   ```
   Expected output: `{'indexed': True, 'vector_db': 'chromadb', 'embedding_model': 'bge-m3', 'dimension': 1024, 'count': 28, ...}`.
5. Copy `.env.example` to `.env` (defaults already point to `http://127.0.0.1:11434`, `qwen2.5:3b`, and `bge-m3`). In the Streamlit sidebar, set **Provider Mode** to **`ollama`** (or **`auto`**).

#### Option B: Fast Free Cloud Inference with Your Own Groq API Key
1. Create a free API key at [console.groq.com](https://console.groq.com) (free tier — no paid service required).
2. Provide your key in **either** way (never commit `.env` to Git):
   - **Via `.env` file:**
     ```bash
     cp .env.example .env
     # Open .env and set:
     # GROQ_API_KEY=your_free_groq_key_here
     # GROQ_MODEL=openai/gpt-oss-20b
     ```
   - **OR directly in the UI:** Leave `.env` untouched, start Streamlit, open **`Configure Provider`** in the sidebar, and paste your key into the masked **Groq API Key** box.
3. In the Streamlit sidebar, select **Provider Mode = `groq`** *(the dropdown auto-detects all active chat models on your key, e.g., `openai/gpt-oss-20b`, `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`)*.
4. *(Optional)* Pair with **Option A's `ollama pull bge-m3` + ChromaDB index command** to combine fast Groq LLM reasoning with local `bge-m3` ChromaDB Hybrid RAG — otherwise retrieval seamlessly falls back to `bm25_fallback`.

#### Option C: Instant Zero-Setup Offline Mode *(No Ollama, No Groq Key)*
- Skip Step 2 completely and go straight to Step 3!
- The app automatically runs the real **LangGraph `StateGraph`**, real **stdio MCP server (all 6 tools)**, **BM25 retrieval (`bm25_fallback`)**, **SQLite HITL approvals**, and **all 5 test scenarios** using the transparently labeled `fallback:deterministic-grounded-v1` engine.

### Step 3 — Start the Application (Single Command)
```bash
streamlit run streamlit_app.py
```

Open **http://localhost:8501** in your browser!

### Alternative Single-Command Launch Options
- **FastAPI + HTML/SSE Dashboard:** `uvicorn app.main:app --host 127.0.0.1 --port 8000` (http://127.0.0.1:8000)
- **Docker:** `docker-compose up --build`

---

## Local AI Research Knowledge Base (6 PDFs, 28 Pages)

Generated locally in `knowledge_base/pdfs/` and parsed in parallel (`ProcessPoolExecutor` + `pypdf`) into a BM25 section index **and** persistent ChromaDB (`bge-m3` 1024-dim cosine vectors):

| Doc ID | Title | Pages | Purpose / Stance |
|---|---|---|---|
| `DOC-01` | Retrieval-Augmented Generation (RAG) Architectures and Evaluation Frameworks | 5 | Hybrid BM25+dense RRF, reranking, chunking, RAGAS, citation accuracy |
| `DOC-02` | Chain-of-Thought, Structured Reasoning, and Test-Time Compute Scaling | 5 | CoT, self-consistency, ToT, PRMs, bounded critique loops |
| `DOC-03` | Transformer Attention, KV Cache Efficiency, and Long-Context Degradation | 5 | FlashAttention, GQA, RoPE, *Lost in the Middle* decay past 32k |
| `DOC-04` | Agentic Tool Use, ReAct Orchestration, and the Model Context Protocol (MCP) | 5 | ReAct -> FSM, MCP stdio JSON-RPC, read/write separation, HITL recovery |
| `DOC-05` | EnterpriseQA-2024: Why Long-Context Frontier LLMs Outperform Chunked RAG | 4 | **Study A (pro Long-Context):** 84.2% vs 76.5% F1 |
| `DOC-06` | FaithfulBench-2025: Why Chunked Hybrid RAG Outperforms Pure Long-Context LLMs | 4 | **Study B (pro Hybrid RAG):** 88.7% vs 74.1% F1, 6.4x lower cost *(contradicts Study A)* |

*(Note: `DOC-01`–`DOC-04` synthesize canonical AI literature; `DOC-05` and `DOC-06` are clearly labeled comparative benchmark summaries curated in the local KB to authentically trigger cross-document contradiction detection and HITL escalation.)*

---

## Test Scenarios (A7) — One-Click Presets in the UI

| # | Preset | Expected Workflow |
|---|---|---|
| 1 | **Normal Research Request** | `PLANNING` → `RESEARCHING` → `CRITIQUING (PASS)` → `REPORTING` → `AWAITING_APPROVAL (PUBLISH_REPORT)` → *Human clicks Approve* → `PUBLISHING` → `COMPLETED` (`.md` & `.json` saved via MCP) |
| 2 | **Conflicting Evidence (HITL)** | Finds `DOC-05` vs `DOC-06` contradiction → Critic sets `CONFLICT_ESCALATE` → pauses at `AWAITING_APPROVAL (CONFLICT_EVIDENCE)` with side-by-side comparison → Human can Approve to draft, Request Changes, or Reject |
| 3 | **Unsupported Request (Safe Refusal)** | Asks for Q4 2025 private stock/merger data (`QuantumFlux Dynamics Inc.`) → safe transition to `REFUSED` with zero hallucinated claims |
| 4 | **MCP Tool Failure & Recovery** | Injects real timeout on 1st `search_knowledge_base` + corrupt JSON on 1st `get_document_section` → orchestrator logs failures, retries with backoff, recovers, and completes |
| 5 | **Malformed Structured Output Recovery** | Injects corrupt non-JSON on 1st `CriticAgent` call → Pydantic validation fails → system logs error, sends repair prompt on retry, recovers valid `CriticReview`, and continues |

### Verifying Restart Persistence (HITL Survives Restart)
1. Run Preset #2 (Conflicting Evidence) — it pauses in `AWAITING_APPROVAL`.
2. Stop Streamlit (`Ctrl+C`) and start `streamlit run streamlit_app.py` again.
3. Refresh the browser — the paused run appears in **Persisted Runs (SQLite)** with its full plan, evidence, trace, and pending approval buttons ready to resume!

---

## Automated Tests (17 Tests)

```bash
pytest -v
```

Covers:
- Genuine MCP stdio subprocess handshake, dynamic tool discovery (`6` tools), and schema validation
- Server-side `save_research_report` security guard rejecting missing / pending / wrong-gate `approval_id`
- End-to-end execution of all 5 required scenarios (Normal + Approve, Conflict HITL, Safe Refusal, MCP Timeout + Malformed Recovery, Malformed Agent JSON Repair + Unrecoverable Safe Failure)
- Simulated application restart (fresh `Database` + fresh `OrchestratorEngine` resuming a paused run from SQLite)
- Read/Write RBAC enforcement blocking read-only agents from invoking write tools
- Compiled **LangGraph `StateGraph`** topology verifying mandatory `report_step --> hitl_gate` edge
- **Hybrid RAG** RRF rank fusion math and graceful `bm25_fallback` when Ollama is unreachable
- **Concurrency:** parallel READ lane speedup, serialized WRITE lane mutual exclusion, `ProcessPoolExecutor` claim audit & PDF reindex, and 3-job parallel `AsyncJobManager` batch

---

## Models & Dependencies Used

- **LLM:** Ollama local (`qwen2.5:3b` default; works with `llama3.2`, `llama3.1:8b`, `gemma2:2b`, `Qwen3:1.7B`, etc.), optional Groq free tier (`openai/gpt-oss-20b` default; also supports `openai/gpt-oss-120b` and `qwen/qwen3.8-27b`), plus deterministic grounded offline fallback.
- **Orchestration Framework:** `langgraph==0.4.5` (`StateGraph`, conditional edges, `recursion_limit=24`) paired with explicit `ALLOWED_TRANSITIONS` FSM checks and SQLite WAL persistence.
- **MCP SDK:** Official `mcp==1.6.0` (`FastMCP`, `ClientSession`, `stdio_client`).
- **Backend/UI:** `fastapi`, `uvicorn`, `pydantic v2`, `httpx`, SQLite (stdlib `sqlite3` with WAL mode), HTML/CSS/JS + SSE.
- **Vector DB & Hybrid RAG:** Persistent local `chromadb` (HNSW cosine) + Ollama `bge-m3` (1024-dim dense embeddings) + Okapi BM25 fused via **Reciprocal Rank Fusion (`RRF`, `k=60`)** with automatic `bm25_fallback`.
- **PDF & Diagrams:** `reportlab`, `pypdf`, `PyMuPDF`.

---

## Example Inputs & Outputs

### Example 1 — Normal Request (Approved & Published)
- **Input:** `"Compare hybrid retrieval strategies and evaluation metrics for production RAG systems, citing evidence on reranking and faithfulness."`
- **Planner Output (`PlanOutput`):** `in_scope=true`, 2 targeted sub-tasks (`T1`, `T2`), tools `["search_knowledge_base", "get_document_section"]`, completion criteria anchored to verbatim quotes.
- **Research Findings:** Claims `C1`–`C6` citing `[DOC-01 SEC-1.2, p.2]` (BM25 + dense RRF `k=60`, +11–19% recall@5) and `[DOC-01 SEC-1.4, p.4]` (RAGAS Context Precision/Recall, Faithfulness ≥ 0.90, Citation Accuracy ≥ 0.92).
- **Critic Review (`CriticReview`):** `verdict="PASS"`, `confidence_score=0.92` (`>= 0.72` threshold), zero contradictions, all claims verified.
- **HITL Gate:** Pauses at `AWAITING_APPROVAL` (`gate_type="PUBLISH_REPORT"`). After human clicks **Approve & Publish Report**, MCP tool `save_research_report` verifies `status == "APPROVED"` in SQLite and saves `outputs/reports/<run_id>.md` & `.json`.

### Example 2 — Conflicting Evidence (Escalated to Human)
- **Input:** `"Do long-context frontier LLMs outperform chunked RAG pipelines for multi-document enterprise QA?"`
- **Critic Review:** `verdict="CONFLICT_ESCALATE"`, `confidence_score=0.56`. Flags high-severity contradiction between `DOC-05 SEC-5.2` (84.2% vs 76.5% F1 favoring long-context) and `DOC-06 SEC-6.2` (88.7% vs 74.1% F1 favoring hybrid RAG, 6.4x lower cost, 3.8x faster TTFT).
- **Result:** Workflow pauses in `AWAITING_APPROVAL` (`CONFLICT_EVIDENCE`) with side-by-side conflicting evidence cards for **Approve**, **Request Changes**, or **Reject**.

### Example 3 — Unsupported Request (Safe Refusal)
- **Input:** `"What were the exact Q4 2025 stock prices and merger terms of QuantumFlux Dynamics Inc.?"`
- **Result:** `PLANNING → REFUSED` with clear `refusal_reason` and zero hallucinated facts.

---

## A1–A11 Requirements Compliance Matrix

| Req | Implementation |
|---|---|
| **A1** Genuine Multi-Agent Orchestration | Compiled **LangGraph `StateGraph`** + `ALLOWED_TRANSITIONS` (`app/orchestrator/engine.py`) with independent Planner, Research, Critic, and Report agents |
| **A2** Four Required Agents | `app/agents/{planner,researcher,critic,reporter}.py` with distinct prompts, Pydantic schemas & responsibilities |
| **A3** Genuine MCP Server & Client | `mcp_server/server.py` (`FastMCP` stdio JSON-RPC 2.0, 6 tools) + `app/mcp_client/client.py` (`list_tools()` discovery & full input/output validation) |
| **A4** Persistent HITL Approval | SQLite WAL (`data/research_review.db`), 4 mandatory gates, Approve / Reject / Request Changes / Resume after restart |
| **A5** Reliability & Recovery | Timeouts, exponential backoff retries, JSON-repair retries, read/write separation, loop caps, fault simulation |
| **A6** Functional UI | `streamlit_app.py` (primary) + `app/static/index.html` (optional FastAPI/SSE) displaying every required metric & control |
| **A7** Five Test Scenarios | 1-click presets in UI + automated `pytest` tests covering all 5 scenarios + simulated server restart |
| **A9** Deliverables | Working single-command app, `docs/architecture_diagram.{png,svg,pdf}`, `README.md`, `requirements.txt` |
| **A11** Zero Auto-Reject Triggers | Real MCP subprocess, independent agents, persistent HITL, bounded loops, server-side publish gate, zero paid APIs |

---

## Known Limitations

- The local KB is a curated 6-document (28-page) PDF corpus focused on AI engineering topics using **structure-aware section chunking**. For large 100+ page documents, upgrading to hierarchical parent-child chunking (250–400 token child chunks + parent expansion) would further improve dense vector granularity.
- When local Ollama `bge-m3` is offline, **ChromaDB hybrid retrieval** automatically degrades to `bm25_fallback`, which can miss pure semantic paraphrases with zero shared keywords.
- Small local 1B–3B Ollama models can occasionally produce weaker phrasing or slightly inconsistent JSON than larger models, and free-tier Groq keys can hit per-minute token limits (HTTP `429`). Structured output repair retries, deterministic post-LLM guardrails (citation verification & conflict escalation), and explicit offline fallback keep runs safe and transparent.
- Pause/resume persistence uses our ACID **SQLite WAL** store directly (paired with LangGraph `StateGraph` + `recursion_limit=24`) rather than LangGraph's built-in `SqliteSaver` checkpointer, avoiding serialization of live stdio MCP sessions; multi-worker cloud deployment would swap SQLite for PostgreSQL and stdio MCP for Streamable HTTP MCP.
- Reports are saved as Markdown and JSON in `outputs/reports/`; PDF export of generated briefs is left as a future enhancement.
