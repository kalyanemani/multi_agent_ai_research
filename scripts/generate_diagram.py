"""Generates crisp SVG, PNG, and PDF architecture diagrams for the Multi-Agent MCP system."""
from __future__ import annotations

from pathlib import Path
import fitz  # PyMuPDF

BASE_DIR = Path(__file__).resolve().parent.parent
DOCS_DIR = BASE_DIR / "docs"
SVG_PATH = DOCS_DIR / "architecture_diagram.svg"
PNG_PATH = DOCS_DIR / "architecture_diagram.png"
PDF_PATH = DOCS_DIR / "architecture_diagram.pdf"

SVG_CONTENT = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1440 940" width="1440" height="940" font-family="Segoe UI, Inter, Arial, sans-serif">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563eb"/>
    </marker>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#d97706"/>
    </marker>
    <marker id="arrRed" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
    </marker>
    <marker id="arrGreen" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#059669"/>
    </marker>
    <filter id="sh" x="-4%" y="-4%" width="108%" height="110%">
      <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#0f172a" flood-opacity="0.10"/>
    </filter>
  </defs>

  <!-- Background -->
  <rect width="1440" height="940" fill="#f8fafc"/>
  <rect x="0" y="0" width="1440" height="86" fill="#0f172a"/>
  <text x="42" y="40" fill="#f8fafc" font-size="25" font-weight="700">Multi-Agent AI Research Review System with MCP</text>
  <text x="42" y="65" fill="#94a3b8" font-size="13">LangGraph StateGraph • Genuine stdio MCP Server • ChromaDB (bge-m3) + BM25 Hybrid RAG (RRF k=60) • SQLite HITL • Parallel R/W Lanes</text>
  <rect x="1090" y="24" width="308" height="38" rx="19" fill="#1e293b" stroke="#334155"/>
  <text x="1244" y="48" fill="#38bdf8" font-size="12" font-weight="700" text-anchor="middle">streamlit run streamlit_app.py</text>

  <!-- Zone 1: User & Web UI -->
  <rect x="30" y="110" width="235" height="250" rx="12" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.5" filter="url(#sh)"/>
  <text x="48" y="136" fill="#1e3a8a" font-size="13" font-weight="700">1. PRESENTATION LAYER</text>
  <rect x="46" y="152" width="203" height="72" rx="8" fill="#ffffff" stroke="#3b82f6" stroke-width="1.5"/>
  <text x="147" y="175" fill="#0f172a" font-size="13" font-weight="700" text-anchor="middle">Streamlit UI (Primary)</text>
  <text x="147" y="193" fill="#475569" font-size="11" text-anchor="middle">Plan • Evidence • Critic • Report</text>
  <text x="147" y="209" fill="#2563eb" font-size="10.5" font-weight="600" text-anchor="middle">Approve / Changes / Reject</text>

  <rect x="46" y="242" width="203" height="98" rx="8" fill="#ffffff" stroke="#60a5fa" stroke-width="1.5"/>
  <text x="147" y="266" fill="#0f172a" font-size="13" font-weight="700" text-anchor="middle">Optional FastAPI + SSE</text>
  <text x="147" y="285" fill="#475569" font-size="11" text-anchor="middle">REST API + SSE Live Stream</text>
  <text x="147" y="302" fill="#475569" font-size="10.5" text-anchor="middle">/api/runs  /api/mcp/tools</text>
  <text x="147" y="319" fill="#475569" font-size="10.5" text-anchor="middle">/api/runs/{id}/approvals/decide</text>

  <!-- Arrow UI <-> FastAPI -->
  <line x1="147" y1="224" x2="147" y2="241" stroke="#2563eb" stroke-width="2" marker-end="url(#arrBlue)" marker-start="url(#arrBlue)"/>

  <!-- Zone 2: Orchestrator & Multi-Agent FSM -->
  <rect x="300" y="110" width="760" height="430" rx="12" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5" filter="url(#sh)"/>
  <text x="320" y="136" fill="#0f172a" font-size="12.5" font-weight="700">2. LANGGRAPH StateGraph ORCHESTRATOR (recursion_limit=24 + ALLOWED_TRANSITIONS + PARALLEL R/W LANES)</text>

  <!-- Agent 1: Planner -->
  <rect x="324" y="164" width="154" height="122" rx="10" fill="#eef2ff" stroke="#6366f1" stroke-width="1.8"/>
  <text x="401" y="188" fill="#312e81" font-size="13" font-weight="700" text-anchor="middle">Planner Agent</text>
  <text x="401" y="206" fill="#4338ca" font-size="10.5" font-weight="600" text-anchor="middle">STATE: PLANNING</text>
  <text x="401" y="226" fill="#334155" font-size="10.5" text-anchor="middle">• Scope check (or REFUSE)</text>
  <text x="401" y="242" fill="#334155" font-size="10.5" text-anchor="middle">• Sub-task decomposition</text>
  <text x="401" y="258" fill="#334155" font-size="10.5" text-anchor="middle">• Selects MCP tools</text>
  <text x="401" y="274" fill="#64748b" font-size="9.5" text-anchor="middle">Schema: PlanOutput</text>

  <!-- Agent 2: Research -->
  <rect x="514" y="164" width="158" height="122" rx="10" fill="#ecfeff" stroke="#0891b2" stroke-width="1.8"/>
  <text x="593" y="188" fill="#164e63" font-size="13" font-weight="700" text-anchor="middle">Research Agent</text>
  <text x="593" y="206" fill="#0e7490" font-size="10.5" font-weight="600" text-anchor="middle">STATE: RESEARCHING</text>
  <text x="593" y="226" fill="#334155" font-size="10.2" text-anchor="middle">• Parallel READ Lane (MCP)</text>
  <text x="593" y="242" fill="#334155" font-size="10.5" text-anchor="middle">• Verbatim quotes &amp; pages</text>
  <text x="593" y="258" fill="#334155" font-size="10.5" text-anchor="middle">• Flags missing info</text>
  <text x="593" y="274" fill="#64748b" font-size="9.5" text-anchor="middle">Schema: ResearchFindings</text>

  <!-- Agent 3: Critic -->
  <rect x="708" y="164" width="158" height="122" rx="10" fill="#fffbeb" stroke="#d97706" stroke-width="1.8"/>
  <text x="787" y="188" fill="#78350f" font-size="13" font-weight="700" text-anchor="middle">Critic Agent</text>
  <text x="787" y="206" fill="#b45309" font-size="10.5" font-weight="600" text-anchor="middle">STATE: CRITIQUING</text>
  <text x="787" y="226" fill="#334155" font-size="10.2" text-anchor="middle">• Multi-process claim audit</text>
  <text x="787" y="242" fill="#334155" font-size="10.5" text-anchor="middle">• Contradiction detection</text>
  <text x="787" y="258" fill="#334155" font-size="10.5" text-anchor="middle">• Confidence &amp; verdict</text>
  <text x="787" y="274" fill="#64748b" font-size="9.5" text-anchor="middle">Schema: CriticReview</text>

  <!-- Agent 4: Report -->
  <rect x="900" y="164" width="142" height="122" rx="10" fill="#ecfdf5" stroke="#059669" stroke-width="1.8"/>
  <text x="971" y="188" fill="#064e3b" font-size="13" font-weight="700" text-anchor="middle">Report Agent</text>
  <text x="971" y="206" fill="#047857" font-size="10.5" font-weight="600" text-anchor="middle">STATE: REPORTING</text>
  <text x="971" y="226" fill="#334155" font-size="10.5" text-anchor="middle">• Drafts ONLY after PASS</text>
  <text x="971" y="242" fill="#334155" font-size="10.5" text-anchor="middle">• Citations &amp; confidence</text>
  <text x="971" y="258" fill="#334155" font-size="10.5" text-anchor="middle">• Cannot self-publish!</text>
  <text x="971" y="274" fill="#64748b" font-size="9.5" text-anchor="middle">Schema: FinalReport</text>

  <!-- Forward arrows between agents -->
  <line x1="478" y1="224" x2="512" y2="224" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="672" y1="224" x2="706" y2="224" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="866" y1="224" x2="898" y2="224" stroke="#059669" stroke-width="2" marker-end="url(#arrGreen)"/>
  <text x="882" y="214" fill="#047857" font-size="9.5" font-weight="700" text-anchor="middle">PASS</text>

  <!-- Revision Loop Arrow (Critic -> Research) -->
  <path d="M 760 286 L 760 322 L 593 322 L 593 288" fill="none" stroke="#d97706" stroke-width="2" stroke-dasharray="6,4" marker-end="url(#arrAmber)"/>
  <rect x="615" y="309" width="128" height="20" rx="4" fill="#fef3c7" stroke="#f59e0b"/>
  <text x="679" y="323" fill="#92400e" font-size="10" font-weight="700" text-anchor="middle">REVISE (max_revisions=2)</text>

  <!-- Refusal Terminal Box -->
  <rect x="324" y="362" width="190" height="62" rx="8" fill="#fef2f2" stroke="#ef4444" stroke-width="1.5"/>
  <text x="419" y="384" fill="#991b1b" font-size="12" font-weight="700" text-anchor="middle">TERMINAL: REFUSED</text>
  <text x="419" y="402" fill="#7f1d1d" font-size="10" text-anchor="middle">Out-of-scope / Insufficient KB evidence</text>
  <text x="419" y="416" fill="#7f1d1d" font-size="9.5" text-anchor="middle">(Zero hallucinated claims)</text>
  <line x1="382" y1="286" x2="382" y2="360" stroke="#dc2626" stroke-width="1.6" stroke-dasharray="5,3" marker-end="url(#arrRed)"/>
  <text x="348" y="330" fill="#b91c1c" font-size="9.5" font-weight="700">out_of_scope</text>

  <!-- HITL Pause Gate Box -->
  <rect x="546" y="360" width="320" height="90" rx="10" fill="#fef3c7" stroke="#d97706" stroke-width="2"/>
  <text x="706" y="382" fill="#78350f" font-size="12.5" font-weight="700" text-anchor="middle">HITL PAUSE: AWAITING_APPROVAL</text>
  <text x="706" y="399" fill="#92400e" font-size="10" text-anchor="middle">Triggers: CONFLICT_EVIDENCE • LOW_CONFIDENCE</text>
  <text x="706" y="413" fill="#92400e" font-size="10" text-anchor="middle">MAX_REVISIONS • MANDATORY PUBLISH_REPORT</text>
  <text x="706" y="432" fill="#78350f" font-size="10" font-weight="700" text-anchor="middle">Actions: Approve | Request Changes | Reject (Resume-safe)</text>

  <!-- Critic -> HITL (Conflict / Low conf / Max rev) -->
  <line x1="806" y1="286" x2="770" y2="358" stroke="#d97706" stroke-width="1.8" marker-end="url(#arrAmber)"/>
  <text x="828" y="334" fill="#b45309" font-size="9.5" font-weight="700">Conflict/LowConf</text>

  <!-- Report -> HITL (Mandatory Publish Gate) -->
  <path d="M 971 286 L 971 398 L 868 398" fill="none" stroke="#d97706" stroke-width="2" marker-end="url(#arrAmber)"/>
  <text x="920" y="389" fill="#b45309" font-size="9.5" font-weight="700" text-anchor="middle">Mandatory Gate</text>

  <!-- Publishing -> Completed -->
  <rect x="900" y="464" width="142" height="58" rx="8" fill="#d1fae5" stroke="#059669" stroke-width="1.8"/>
  <text x="971" y="486" fill="#064e3b" font-size="11.5" font-weight="700" text-anchor="middle">PUBLISHING</text>
  <text x="971" y="502" fill="#065f46" font-size="10" text-anchor="middle">→ COMPLETED</text>
  <text x="971" y="515" fill="#065f46" font-size="9" text-anchor="middle">(Requires approval_id)</text>
  <path d="M 810 450 L 810 493 L 898 493" fill="none" stroke="#059669" stroke-width="2" marker-end="url(#arrGreen)"/>
  <text x="854" y="485" fill="#047857" font-size="9.5" font-weight="700" text-anchor="middle">APPROVED</text>

  <!-- Reliability / Safety Strip -->
  <rect x="324" y="464" width="462" height="62" rx="8" fill="#f1f5f9" stroke="#64748b" stroke-width="1.3"/>
  <text x="340" y="485" fill="#0f172a" font-size="11.5" font-weight="700">RELIABILITY, VALIDATION &amp; LOOP-PREVENTION GUARDS</text>
  <text x="340" y="502" fill="#334155" font-size="10">• Timeouts + exp backoff retries  • Pydantic JSON repair  • Serialized WRITE Lane</text>
  <text x="340" y="517" fill="#334155" font-size="10">• Caps: max_agent_calls=16, max_tool_calls=28, max_human_rounds=3, recursion=24</text>

  <!-- Zone 3: Zero-Cost LLM Adapter -->
  <rect x="1095" y="110" width="315" height="250" rx="12" fill="#f5f3ff" stroke="#a78bfa" stroke-width="1.5" filter="url(#sh)"/>
  <text x="1115" y="136" fill="#4c1d95" font-size="13" font-weight="700">3. ZERO-COST LLM ADAPTER</text>
  <rect x="1115" y="154" width="275" height="52" rx="8" fill="#ffffff" stroke="#8b5cf6"/>
  <text x="1252" y="176" fill="#0f172a" font-size="12" font-weight="700" text-anchor="middle">1. Local Ollama (Primary)</text>
  <text x="1252" y="194" fill="#475569" font-size="10.5" text-anchor="middle">qwen2.5:3b / llama3.2 (localhost:11434)</text>

  <rect x="1115" y="218" width="275" height="52" rx="8" fill="#ffffff" stroke="#a78bfa"/>
  <text x="1252" y="240" fill="#0f172a" font-size="12" font-weight="700" text-anchor="middle">2. Groq Free Tier (Optional)</text>
  <text x="1252" y="258" fill="#475569" font-size="10.5" text-anchor="middle">openai/gpt-oss-20b (if GROQ_API_KEY set)</text>

  <rect x="1115" y="282" width="275" height="58" rx="8" fill="#ffffff" stroke="#c4b5fd" stroke-dasharray="5,3"/>
  <text x="1252" y="304" fill="#0f172a" font-size="12" font-weight="700" text-anchor="middle">3. Grounded Fallback Engine</text>
  <text x="1252" y="320" fill="#475569" font-size="10" text-anchor="middle">Zero-cost offline mode (explicitly labeled)</text>
  <text x="1252" y="333" fill="#6d28d9" font-size="9.5" text-anchor="middle">Never uses paid APIs • JSON-repair retry</text>

  <!-- FastAPI -> Orchestrator arrow -->
  <line x1="250" y1="290" x2="298" y2="290" stroke="#2563eb" stroke-width="2" marker-end="url(#arrBlue)" marker-start="url(#arrBlue)"/>
  <!-- Orchestrator -> LLM arrow -->
  <line x1="1060" y1="224" x2="1093" y2="224" stroke="#475569" stroke-width="2" marker-end="url(#arr)"/>

  <!-- Zone 4: Genuine MCP Process Boundary -->
  <rect x="30" y="578" width="1030" height="328" rx="12" fill="#f0f9ff" stroke="#0284c7" stroke-width="2" stroke-dasharray="8,4" filter="url(#sh)"/>
  <text x="52" y="606" fill="#0c4a6e" font-size="13.5" font-weight="700">4. GENUINE MCP CLIENT–SERVER PROCESS BOUNDARY (stdio / JSON-RPC 2.0 • Official mcp==1.6.0 SDK)</text>

  <!-- MCP Client -->
  <rect x="52" y="630" width="286" height="145" rx="10" fill="#ffffff" stroke="#0284c7" stroke-width="1.8"/>
  <text x="195" y="654" fill="#0c4a6e" font-size="13" font-weight="700" text-anchor="middle">MCP Research Client</text>
  <text x="195" y="672" fill="#0369a1" font-size="10.5" font-weight="600" text-anchor="middle">app/mcp_client/client.py</text>
  <text x="70" y="696" fill="#334155" font-size="10.5">• Spawns server subprocess (stdio)</text>
  <text x="70" y="714" fill="#334155" font-size="10.5">• initialize() &amp; list_tools() discovery</text>
  <text x="70" y="732" fill="#334155" font-size="10.5">• Read/Write RBAC mode check</text>
  <text x="70" y="750" fill="#334155" font-size="10.5">• Pydantic output validation + retry</text>

  <!-- JSON-RPC Pipe -->
  <line x1="338" y1="702" x2="424" y2="702" stroke="#0284c7" stroke-width="2.5" marker-end="url(#arrBlue)" marker-start="url(#arrBlue)"/>
  <rect x="345" y="676" width="72" height="22" rx="4" fill="#e0f2fe" stroke="#38bdf8"/>
  <text x="381" y="691" fill="#0369a1" font-size="9.5" font-weight="700" text-anchor="middle">JSON-RPC</text>
  <text x="381" y="720" fill="#0369a1" font-size="9.5" text-anchor="middle">stdin/stdout</text>

  <!-- MCP Server -->
  <rect x="426" y="624" width="612" height="260" rx="10" fill="#ffffff" stroke="#0f172a" stroke-width="2"/>
  <text x="448" y="649" fill="#0f172a" font-size="13.5" font-weight="700">Standalone MCP Server (mcp_server/server.py — FastMCP)</text>

  <!-- Read-Only Tools -->
  <rect x="446" y="666" width="276" height="198" rx="8" fill="#ecfeff" stroke="#0891b2" stroke-width="1.4"/>
  <text x="462" y="688" fill="#155e75" font-size="11.5" font-weight="700">READ-ONLY TOOLS (No Side Effects)</text>
  <rect x="460" y="700" width="248" height="33" rx="5" fill="#fff" stroke="#67e8f9"/>
  <text x="470" y="721" fill="#0f172a" font-size="11" font-family="Consolas, monospace">list_knowledge_base_documents()</text>
  <rect x="460" y="740" width="248" height="33" rx="5" fill="#fff" stroke="#67e8f9"/>
  <text x="470" y="761" fill="#0f172a" font-size="11" font-family="Consolas, monospace">search_knowledge_base(query, ...)</text>
  <rect x="460" y="780" width="248" height="33" rx="5" fill="#fff" stroke="#67e8f9"/>
  <text x="470" y="801" fill="#0f172a" font-size="11" font-family="Consolas, monospace">get_document_section(doc, sec)</text>
  <rect x="460" y="820" width="248" height="33" rx="5" fill="#fff" stroke="#67e8f9"/>
  <text x="470" y="841" fill="#0f172a" font-size="11" font-family="Consolas, monospace">get_approval_status(approval_id)</text>

  <!-- Write Tools -->
  <rect x="740" y="666" width="278" height="198" rx="8" fill="#fef3c7" stroke="#d97706" stroke-width="1.4"/>
  <text x="756" y="688" fill="#92400e" font-size="11.5" font-weight="700">WRITE TOOLS (Stateful / Gated)</text>
  <rect x="754" y="704" width="250" height="62" rx="5" fill="#fff" stroke="#f59e0b"/>
  <text x="764" y="724" fill="#0f172a" font-size="10.8" font-family="Consolas, monospace" font-weight="700">request_human_approval(...)</text>
  <text x="764" y="741" fill="#475569" font-size="10">Persists PENDING gate record in SQLite.</text>
  <text x="764" y="756" fill="#475569" font-size="10">Returns validated ApprovalRequestReceipt.</text>

  <rect x="754" y="778" width="250" height="74" rx="5" fill="#fff7ed" stroke="#dc2626" stroke-width="1.6"/>
  <text x="764" y="798" fill="#991b1b" font-size="10.8" font-family="Consolas, monospace" font-weight="700">save_research_report(...)</text>
  <text x="764" y="815" fill="#7f1d1d" font-size="10" font-weight="700">HARD SERVER-SIDE SECURITY GUARD:</text>
  <text x="764" y="830" fill="#7f1d1d" font-size="9.8">Rejects unless SQLite approval_id is</text>
  <text x="764" y="843" fill="#7f1d1d" font-size="9.8">APPROVED + gate_type=PUBLISH_REPORT.</text>

  <!-- Fault injection box inside Zone 4 -->
  <rect x="52" y="795" width="286" height="88" rx="8" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.4"/>
  <text x="68" y="817" fill="#991b1b" font-size="11.5" font-weight="700">FAILURE &amp; RECOVERY PATHS</text>
  <text x="68" y="835" fill="#7f1d1d" font-size="10">• Timeout → wait_for() → exp backoff retry</text>
  <text x="68" y="851" fill="#7f1d1d" font-size="10">• Malformed MCP JSON → schema reject → retry</text>
  <text x="68" y="867" fill="#7f1d1d" font-size="10">• Bad LLM JSON → repair prompt → retry/FAILED</text>

  <!-- Orchestrator -> MCP Client arrow -->
  <path d="M 593 540 L 593 560 L 195 560 L 195 628" fill="none" stroke="#0284c7" stroke-width="2" marker-end="url(#arrBlue)"/>

  <!-- Zone 5: Persistence & Local Knowledge Base -->
  <rect x="1095" y="390" width="315" height="516" rx="12" fill="#f8fafc" stroke="#64748b" stroke-width="1.6" filter="url(#sh)"/>
  <text x="1115" y="418" fill="#0f172a" font-size="13" font-weight="700">5. LOCAL STORAGE &amp; CORPUS</text>

  <rect x="1115" y="438" width="275" height="196" rx="8" fill="#ffffff" stroke="#334155" stroke-width="1.6"/>
  <text x="1252" y="462" fill="#0f172a" font-size="13" font-weight="700" text-anchor="middle">SQLite (WAL Mode)</text>
  <text x="1252" y="479" fill="#64748b" font-size="10" text-anchor="middle">data/research_review.db</text>
  <text x="1132" y="502" fill="#334155" font-size="10.5">• runs (checkpoints &amp; artifacts)</text>
  <text x="1132" y="520" fill="#334155" font-size="10.5">• state_transitions (audit trail)</text>
  <text x="1132" y="538" fill="#334155" font-size="10.5">• tool_calls (latency, retries, mode)</text>
  <text x="1132" y="556" fill="#334155" font-size="10.5">• approval_requests (HITL gates)</text>
  <text x="1132" y="574" fill="#334155" font-size="10.5">• reports (approved artifacts)</text>
  <text x="1132" y="592" fill="#334155" font-size="10.5">• trace_events (SSE replay)</text>
  <text x="1252" y="618" fill="#059669" font-size="10" font-weight="700" text-anchor="middle">Survives Application Restart ✓</text>

  <rect x="1115" y="654" width="275" height="130" rx="8" fill="#ffffff" stroke="#0891b2" stroke-width="1.6"/>
  <text x="1252" y="678" fill="#155e75" font-size="12.5" font-weight="700" text-anchor="middle">Hybrid RAG + PDF Corpus</text>
  <text x="1252" y="695" fill="#64748b" font-size="9.8" text-anchor="middle">6 PDFs (28 pp) • ChromaDB (bge-m3)</text>
  <text x="1132" y="718" fill="#334155" font-size="10">DOC-01..04: RAG, CoT/PRM, Attn, MCP</text>
  <text x="1132" y="735" fill="#b45309" font-size="10" font-weight="600">DOC-05 (A) vs DOC-06 (B) Conflict</text>
  <text x="1132" y="752" fill="#0369a1" font-size="9.8" font-weight="600">BM25 + 1024-dim Cosine + RRF (k=60)</text>
  <text x="1132" y="771" fill="#475569" font-size="9.5">ProcessPoolExecutor PDF index rebuild</text>

  <rect x="1115" y="802" width="275" height="82" rx="8" fill="#ecfdf5" stroke="#059669" stroke-width="1.6"/>
  <text x="1252" y="828" fill="#064e3b" font-size="12.5" font-weight="700" text-anchor="middle">Published Reports Output</text>
  <text x="1252" y="846" fill="#065f46" font-size="10.2" text-anchor="middle">outputs/reports/&lt;run_id&gt;.md &amp; .json</text>
  <text x="1252" y="866" fill="#047857" font-size="9.8" font-weight="700" text-anchor="middle">Written ONLY via gated MCP write tool</text>

  <!-- Connections to Zone 5 -->
  <line x1="1060" y1="490" x2="1113" y2="490" stroke="#334155" stroke-width="1.8" marker-end="url(#arr)" marker-start="url(#arr)"/>
  <line x1="1038" y1="715" x2="1113" y2="715" stroke="#0891b2" stroke-width="1.8" marker-end="url(#arrBlue)" marker-start="url(#arrBlue)"/>
  <line x1="1038" y1="840" x2="1113" y2="840" stroke="#059669" stroke-width="1.8" marker-end="url(#arrGreen)"/>
  <path d="M 1038 745 L 1076 745 L 1076 565 L 1113 565" fill="none" stroke="#d97706" stroke-width="1.8" marker-end="url(#arrAmber)" marker-start="url(#arrAmber)"/>

  <!-- Footer -->
  <text x="42" y="925" fill="#64748b" font-size="10.5">Assessment A — Multi-Agent AI Research Review System with MCP • Zero paid APIs • Solid arrows: primary flow • Dashed amber/red: retry, conflict, refusal &amp; failure recovery paths</text>
</svg>
"""


def main() -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    SVG_PATH.write_text(SVG_CONTENT, encoding="utf-8")

    # Render crisp PNG and PDF using PyMuPDF
    svg_doc = fitz.open(stream=SVG_CONTENT.encode("utf-8"), filetype="svg")
    pdf_bytes = svg_doc.convert_to_pdf()
    PDF_PATH.write_bytes(pdf_bytes)

    pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    page = pdf_doc[0]
    pix = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
    pix.save(str(PNG_PATH))

    print(f"Saved SVG: {SVG_PATH} ({SVG_PATH.stat().st_size} bytes)")
    print(f"Saved PNG: {PNG_PATH} ({pix.width}x{pix.height}, {PNG_PATH.stat().st_size} bytes)")
    print(f"Saved PDF: {PDF_PATH} ({PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
