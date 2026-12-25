"""Streamlit Dashboard — Multi-Agent AI Research Review System with MCP.

Theme: Dark Teal (#062226 / #0B3B40 / #0F4C54) & Crisp White (#FFFFFF)

Single-command launch:
    streamlit run streamlit_app.py

Integrates directly with:
  - Explicit FSM Orchestrator (app/orchestrator/engine.py)
  - Genuine stdio JSON-RPC 2.0 MCP Server (mcp_server/server.py)
  - Persistent SQLite database (data/research_review.db) surviving restarts
  - Zero-cost LLM stack: Local Ollama -> Groq Free Tier -> Grounded Fallback
"""
from __future__ import annotations

import asyncio
import hmac
import html
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.core.config import BASE_DIR, settings  # noqa: E402
from app.core.schemas import ApprovalGateType, WorkflowState  # noqa: E402
from app.llm.client import LLMClient  # noqa: E402
from app.orchestrator.engine import OrchestratorEngine  # noqa: E402
from app.storage.db import Database  # noqa: E402


# ---------------------------------------------------------------------------
# Page Setup & Dark-Teal + White High-Contrast Design System
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Research Review System • MCP",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root {
        --teal-950: #062226;
        --teal-900: #0B3B40;
        --teal-800: #0F4C54;
        --teal-700: #13616A;
        --teal-600: #0B7F75;
        --teal-500: #14B8A6;
        --teal-100: #E2F0F0;
        --teal-50:  #F2F7F7;
        --white:    #FFFFFF;
        --ink:      #0A2428;
        --muted:    #2E5358;
        --border:   #B8D3D5;
      }

      /* Global Main Canvas */
      .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
        background-color: var(--teal-50) !important;
        color: var(--ink) !important;
      }
      .block-container { padding-top: 1.15rem; padding-bottom: 5.5rem; max-width: 1360px; }

      /* Main Area Crisp Typography */
      section.main h1, section.main h2, section.main h3,
      section.main h4, section.main h5, section.main h6 {
        color: #072C31 !important;
      }
      section.main [data-testid="stCaptionContainer"],
      section.main [data-testid="stCaptionContainer"] p {
        color: #2E5358 !important;
        font-size: 12.8px !important;
      }
      section.main code {
        background-color: #E2F0F0 !important;
        color: #073035 !important;
        border: 1px solid #C2DCDD;
        border-radius: 4px;
        padding: 1px 5px;
      }
      section.main pre, section.main [data-testid="stCodeBlock"] pre {
        background-color: #07282C !important;
        color: #F2FBFB !important;
        border-radius: 8px !important;
      }
      section.main pre code {
        background: transparent !important;
        color: #F2FBFB !important;
        border: none !important;
      }

      /* Main Area Expanders (never leak into sidebar!) */
      section.main [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        border: 1px solid #B8D3D5 !important;
        border-radius: 10px !important;
      }
      section.main [data-testid="stExpander"] summary,
      section.main [data-testid="stExpander"] summary span,
      section.main [data-testid="stExpander"] summary p {
        background-color: #EAF4F4 !important;
        color: #072C31 !important;
        font-weight: 700 !important;
      }

      /* Main Area Buttons */
      section.main button[kind="primary"],
      section.main [data-testid="stDownloadButton"] button {
        background: #0F4C54 !important;
        border: 1px solid #07282C !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
      }
      section.main button[kind="primary"] p,
      section.main button[kind="primary"] span,
      section.main [data-testid="stDownloadButton"] button p {
        color: #FFFFFF !important;
      }
      section.main button[kind="primary"]:hover { background: #13616A !important; }
      section.main button[kind="secondary"] {
        background: #FFFFFF !important;
        border: 1.5px solid #0F4C54 !important;
        color: #0B3B40 !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
      }
      section.main button[kind="secondary"] p,
      section.main button[kind="secondary"] span {
        color: #0B3B40 !important;
      }
      section.main button[kind="secondary"]:hover { background: #E3F1F1 !important; }

      /* Sidebar — Rich Dark Teal + 100% Visible Crisp White Headers & Labels + Always-Visible Scrollbar */
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #062226 0%, #0B3B40 55%, #0F4C54 100%) !important;
        border-right: 1px solid #165B63;
        height: 100vh !important;
        overflow-y: scroll !important;
        scrollbar-width: thin;
        scrollbar-color: #2DD4BF rgba(255,255,255,0.10);
      }
      section[data-testid="stSidebar"] > div:first-child,
      section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
      section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        overflow-y: auto !important;
        max-height: 100vh !important;
        padding-top: 1.4rem !important;
        padding-bottom: 2.5rem !important;
        scrollbar-width: thin;
        scrollbar-color: #2DD4BF rgba(255,255,255,0.10);
      }
      section[data-testid="stSidebar"]::-webkit-scrollbar,
      section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar {
        width: 9px;
      }
      section[data-testid="stSidebar"]::-webkit-scrollbar-track,
      section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar-track {
        background: rgba(6, 34, 38, 0.75);
        border-radius: 6px;
      }
      section[data-testid="stSidebar"]::-webkit-scrollbar-thumb,
      section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar-thumb {
        background: #2DD4BF;
        border-radius: 6px;
        border: 2px solid #0B3B40;
      }
      section[data-testid="stSidebar"]::-webkit-scrollbar-thumb:hover,
      section[data-testid="stSidebar"] [data-testid="stSidebarContent"]::-webkit-scrollbar-thumb:hover {
        background: #5EEAD4;
      }
      section[data-testid="stSidebar"] [data-testid="stHeadingWithActionElements"] h1,
      section[data-testid="stSidebar"] [data-testid="stHeadingWithActionElements"] h2,
      section[data-testid="stSidebar"] [data-testid="stHeadingWithActionElements"] h3,
      section[data-testid="stSidebar"] [data-testid="stHeadingWithActionElements"] h4,
      section[data-testid="stSidebar"] [data-testid="stHeadingWithActionElements"] h5,
      section[data-testid="stSidebar"] [data-testid="stHeadingWithActionElements"] h6,
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4,
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h5,
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h6,
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span,
      section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
      section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
      section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
      section[data-testid="stSidebar"] [data-testid="stCheckbox"] label span,
      section[data-testid="stSidebar"] [data-testid="stCheckbox"] p {
        color: #FFFFFF !important;
      }
      section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #CFE9EB !important;
      }
      section[data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.22) !important;
      }
      section[data-testid="stSidebar"] details,
      section[data-testid="stSidebar"] [data-testid="stExpander"] {
        background: rgba(255,255,255,0.08) !important;
        border: 1px solid rgba(255,255,255,0.26) !important;
        border-radius: 10px !important;
      }
      section[data-testid="stSidebar"] details summary,
      section[data-testid="stSidebar"] [data-testid="stExpander"] summary,
      section[data-testid="stSidebar"] [data-testid="stExpander"] summary span,
      section[data-testid="stSidebar"] [data-testid="stExpander"] summary p,
      section[data-testid="stSidebar"] [data-testid="stExpander"] summary div {
        background: transparent !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
      }
      section[data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
        fill: #FFFFFF !important;
        color: #FFFFFF !important;
      }
      section[data-testid="stSidebar"] [data-testid="stExpanderDetails"] {
        background: transparent !important;
      }
      /* White inputs & selectboxes inside sidebar with crisp dark-teal text */
      section[data-testid="stSidebar"] input[type="text"],
      section[data-testid="stSidebar"] input[type="password"],
      section[data-testid="stSidebar"] input[type="number"] {
        background-color: #FFFFFF !important;
        color: #0A2428 !important;
        border: 1px solid #CBE0E1 !important;
        border-radius: 6px !important;
      }
      section[data-testid="stSidebar"] input::placeholder {
        color: #4D6B70 !important;
      }
      section[data-testid="stSidebar"] div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #0A2428 !important;
        border: 1px solid #CBE0E1 !important;
      }
      section[data-testid="stSidebar"] div[data-baseweb="select"] * {
        color: #0A2428 !important;
      }
      /* Dropdown popover rendered at document root */
      div[data-baseweb="popover"],
      div[data-baseweb="popover"] ul,
      div[data-baseweb="popover"] li,
      div[role="listbox"],
      div[role="option"] {
        background-color: #FFFFFF !important;
        color: #0A2428 !important;
      }
      div[role="option"]:hover,
      div[role="option"][aria-selected="true"] {
        background-color: #D8EEEE !important;
        color: #062226 !important;
        font-weight: 700 !important;
      }
      /* Sidebar buttons */
      section[data-testid="stSidebar"] button[kind="secondary"] {
        background: #104D55 !important;
        border: 1px solid #419099 !important;
        color: #FFFFFF !important;
        text-align: left !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
      }
      section[data-testid="stSidebar"] button[kind="secondary"] p,
      section[data-testid="stSidebar"] button[kind="secondary"] span {
        color: #FFFFFF !important;
      }
      section[data-testid="stSidebar"] button[kind="secondary"]:hover {
        background: #166B75 !important;
        border-color: #5EEAD4 !important;
      }
      section[data-testid="stSidebar"] button[kind="primary"] {
        background: #2DD4BF !important;
        border: 1px solid #5EEAD4 !important;
        color: #052024 !important;
        font-weight: 800 !important;
        border-radius: 8px !important;
      }
      section[data-testid="stSidebar"] button[kind="primary"] p,
      section[data-testid="stSidebar"] button[kind="primary"] span {
        color: #052024 !important;
      }
      /* Crisp custom section heading inside sidebar */
      .sb-heading {
        font-size: 11.5px;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #7BF0E2 !important;
        margin: 12px 0 6px 2px;
      }
      .sidebar-brand {
        padding: 4px 2px 10px 2px;
        border-bottom: 1px solid rgba(255,255,255,0.22);
        margin-bottom: 12px;
      }
      .sidebar-brand h2 { margin: 0; font-size: 1.25rem; font-weight: 800; color: #FFFFFF !important; }
      .sidebar-brand p  { margin: 3px 0 0 0; font-size: 12px; color: #D4ECEE !important; }
      .status-row {
        display: flex; justify-content: space-between; font-size: 12.2px;
        padding: 4px 0; border-bottom: 1px dashed rgba(255,255,255,0.22);
        color: #E8F6F7 !important;
      }
      .status-row b { color: #5EEAD4 !important; }

      /* Hero Header */
      .hero {
        background: linear-gradient(120deg, #062226 0%, #0B3B40 60%, #13616A 100%);
        color: #FFFFFF;
        padding: 1.2rem 1.55rem;
        border-radius: 14px;
        margin-bottom: 1rem;
        box-shadow: 0 8px 24px rgba(11, 59, 64, 0.16);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
      }
      .hero-title { font-size: 1.5rem; font-weight: 800; letter-spacing: -0.02em; margin: 0; color: #FFFFFF !important; }
      .hero-sub { font-size: 0.88rem; color: #DCF0F1 !important; margin: 4px 0 0 0; }
      .hero-badges { display: flex; flex-wrap: wrap; gap: 7px; }
      .h-badge {
        background: rgba(255,255,255,0.16);
        border: 1px solid rgba(255,255,255,0.40);
        color: #FFFFFF !important;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 11.5px;
        font-weight: 700;
      }
      .h-badge.teal { background: #14B8A6; border-color: #5EEAD4; color: #052024 !important; }

      /* Tabs */
      button[data-baseweb="tab"] {
        color: #2E5358 !important;
        font-weight: 700 !important;
        font-size: 0.9rem !important;
        padding: 10px 14px !important;
      }
      button[data-baseweb="tab"]:hover { color: #062226 !important; }
      button[data-baseweb="tab"][aria-selected="true"] {
        color: #072C31 !important;
        font-weight: 800 !important;
      }
      div[data-baseweb="tab-highlight"] { background-color: #0B7F75 !important; height: 3px !important; }

      /* Metric KPI Cards */
      div[data-testid="stMetric"] {
        background: #FFFFFF !important;
        border: 1px solid #B8D3D5 !important;
        border-top: 4px solid #0F4C54 !important;
        border-radius: 10px !important;
        padding: 10px 12px !important;
      }
      div[data-testid="stMetricLabel"] p {
        color: #2E5358 !important;
        font-weight: 800 !important;
        font-size: 11px !important;
        text-transform: uppercase;
        letter-spacing: .04em;
      }
      div[data-testid="stMetricValue"] div { color: #072C31 !important; font-weight: 800 !important; }
      div[data-testid="stMetricDelta"] div { color: #065F46 !important; font-weight: 700 !important; }

      /* Status Pills */
      .pill {
        display: inline-block; padding: 3px 10px; border-radius: 999px;
        font-size: 11px; font-weight: 800; margin-right: 6px; margin-bottom: 4px;
        border: 1px solid #9EC3C5; background: #E7F3F3; color: #0A383D !important;
      }
      .pill-dark  { background: #0B3B40; border-color: #07282C; color: #FFFFFF !important; }
      .pill-ok    { background: #E3F6EE; border-color: #059669; color: #064E3B !important; }
      .pill-warn  { background: #FFF4DC; border-color: #C26A00; color: #78350F !important; }
      .pill-err   { background: #FDE8E8; border-color: #C81E1E; color: #7F1D1D !important; }
      .pill-read  { background: #DDF4F2; border-color: #0B7F75; color: #074440 !important; }
      .pill-write { background: #0F4C54; border-color: #07282C; color: #FFFFFF !important; }

      /* Clean custom white card wrapper */
      .white-card {
        background: #FFFFFF;
        border: 1px solid #B8D3D5;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
        box-shadow: 0 2px 10px rgba(11,59,64,0.04);
      }
      .sec-label {
        font-size: 11.5px; font-weight: 800; text-transform: uppercase;
        letter-spacing: 0.08em; color: #0B7F75 !important; margin-bottom: 6px;
      }

      /* FSM Step Ribbon */
      .fsm-strip { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; margin: 10px 0 8px 0; }
      .fsm-node {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 11px; font-weight: 700; padding: 5px 10px; border-radius: 7px;
        border: 1px solid #B8D3D5; background: #EDF4F4; color: #2E5358 !important;
      }
      .fsm-done   { background: #D9F2EE; border-color: #0B7F75; color: #064440 !important; }
      .fsm-active { background: #0F4C54; border-color: #062226; color: #FFFFFF !important; }
      .fsm-pause  { background: #FFF0CC; border-color: #C26A00; color: #78350F !important; }
      .fsm-bad    { background: #FDE8E8; border-color: #C81E1E; color: #7F1D1D !important; }
      .fsm-arrow  { color: #3D6B70 !important; font-size: 12px; font-weight: 800; }

      /* HITL Approval Panel */
      .hitl-box {
        background: #FFFDF7;
        border: 2px solid #C26A00;
        border-left: 7px solid #C26A00;
        border-radius: 12px;
        padding: 15px 18px;
        margin: 10px 0 12px 0;
        box-shadow: 0 4px 16px rgba(194,106,0,0.10);
      }
      .hitl-box h4 { margin: 8px 0 4px 0; color: #78350F !important; font-size: 1.05rem; font-weight: 800; }
      .hitl-box p  { margin: 0; color: #1F2D30 !important; font-size: 0.93rem; }

      /* Quote, Conflict & Report Cards */
      .quote-box {
        border-left: 4px solid #0B7F75;
        background: #ECF6F6;
        color: #0A2428 !important;
        padding: 9px 13px;
        border-radius: 0 8px 8px 0;
        font-size: 13px;
        margin-top: 7px;
      }
      .quote-box b { color: #073B3F !important; }
      .conflict-card {
        background: #FFFFFF;
        border: 1.5px solid #C81E1E;
        border-top: 5px solid #C81E1E;
        border-radius: 9px;
        padding: 11px 13px;
        margin-top: 6px;
        color: #0A2428 !important;
      }
      .report-paper {
        background: #FFFFFF;
        border: 1px solid #B8D3D5;
        border-top: 5px solid #0B3B40;
        border-radius: 12px;
        padding: 18px 22px;
        margin-bottom: 10px;
      }

      /* Bottom Chat Input — Crisp white bar, dark ink, dark-teal border */
      [data-testid="stBottom"], [data-testid="stBottomBlockContainer"] {
        background-color: #F2F7F7 !important;
      }
      div[data-testid="stChatInput"] {
        border: 2px solid #0F4C54 !important;
        border-radius: 12px !important;
        background: #FFFFFF !important;
      }
      div[data-testid="stChatInput"] textarea {
        color: #0A2428 !important;
        background: #FFFFFF !important;
      }
      div[data-testid="stChatInput"] textarea::placeholder {
        color: #4D6B70 !important;
        opacity: 1 !important;
      }
      div[data-testid="stChatInput"] button {
        background: #0F4C54 !important;
        color: #FFFFFF !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


PRESETS = [
    {
        "id": "normal",
        "label": "1. Normal Request (PASS → Publish)",
        "question": "Compare hybrid retrieval strategies and evaluation metrics for production RAG systems, citing evidence on reranking and faithfulness.",
        "confidence_threshold": 0.72,
        "max_revisions": 2,
        "timeout": False,
        "malformed_mcp": False,
        "malformed_llm": False,
        "unrecoverable_llm": False,
    },
    {
        "id": "conflict",
        "label": "2. Conflicting Evidence (HITL)",
        "question": "Do long-context frontier LLMs outperform chunked RAG pipelines for multi-document enterprise QA?",
        "confidence_threshold": 0.72,
        "max_revisions": 2,
        "timeout": False,
        "malformed_mcp": False,
        "malformed_llm": False,
        "unrecoverable_llm": False,
    },
    {
        "id": "unsupported",
        "label": "3. Unsupported Request (Refusal)",
        "question": "What were the exact Q4 2025 stock prices and merger terms of QuantumFlux Dynamics Inc.?",
        "confidence_threshold": 0.72,
        "max_revisions": 2,
        "timeout": False,
        "malformed_mcp": False,
        "malformed_llm": False,
        "unrecoverable_llm": False,
    },
    {
        "id": "mcp_failure",
        "label": "4. MCP Failure & Recovery",
        "question": "Explain how the Model Context Protocol (MCP) separates read and write tools and handles failure recovery.",
        "confidence_threshold": 0.72,
        "max_revisions": 2,
        "timeout": True,
        "malformed_mcp": True,
        "malformed_llm": False,
        "unrecoverable_llm": False,
    },
    {
        "id": "malformed_output",
        "label": "5. Malformed JSON Repair",
        "question": "Summarize test-time compute scaling, Process Reward Models, and why bounded critique loops need iteration caps.",
        "confidence_threshold": 0.72,
        "max_revisions": 2,
        "timeout": False,
        "malformed_mcp": False,
        "malformed_llm": True,
        "unrecoverable_llm": False,
    },
]

FSM_ORDER = [
    "CREATED",
    "PLANNING",
    "RESEARCHING",
    "CRITIQUING",
    "REPORTING",
    "AWAITING_APPROVAL",
    "PUBLISHING",
    "COMPLETED",
]


# ---------------------------------------------------------------------------
# Helpers (HTML escaping, auth check, Windows ProactorEventLoop for MCP stdio)
# ---------------------------------------------------------------------------
def esc(value: Any) -> str:
    """HTML-escape any dynamic text before rendering inside unsafe_allow_html blocks (CWE-79 fix)."""
    return html.escape(str(value if value is not None else ""), quote=True)


def run_async(coro):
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


def get_db() -> Database:
    return Database()


def make_engine(
    *,
    ollama_model: Optional[str] = None,
    groq_model: Optional[str] = None,
    groq_api_key: Optional[str] = None,
) -> OrchestratorEngine:
    db = get_db()
    llm = LLMClient(
        ollama_model_override=ollama_model or None,
        groq_model_override=groq_model or None,
        groq_api_key_override=groq_api_key if groq_api_key else None,
    )
    return OrchestratorEngine(db=db, llm=llm)


@st.cache_data(ttl=25, show_spinner=False)
def cached_probe(groq_key_present: bool, groq_key_val: str) -> dict[str, Any]:
    llm = LLMClient(groq_api_key_override=groq_key_val if groq_key_present else None)
    return run_async(llm.probe_status())


@st.cache_data(ttl=120, show_spinner=False)
def cached_mcp_and_kb() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    async def _fetch():
        from app.mcp_client.client import MCPResearchClient
        from app.core.schemas import ToolAccessMode
        async with MCPResearchClient.connect(db_path=get_db().db_path) as client:
            tools = client.list_discovered_tools()
            kb = await client.call_tool(
                "list_knowledge_base_documents",
                {},
                allowed_modes={ToolAccessMode.READ},
            )
            return tools, kb
    return run_async(_fetch())


def execute_with_live_ui(label: str, run_id: str, worker_fn) -> dict[str, Any]:
    """Run workflow in a background thread and stream live SQLite trace events."""
    db = get_db()
    result_holder: dict[str, Any] = {}
    error_holder: list[Exception] = []

    def _target():
        try:
            result_holder["snap"] = run_async(worker_fn())
        except Exception as exc:  # pragma: no cover
            error_holder.append(exc)

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()

    last_event_id = 0
    with st.status(label, expanded=True) as status_box:
        log_area = st.empty()
        lines: list[str] = []
        while thread.is_alive():
            new_events = db.list_trace_events(run_id, after_id=last_event_id)
            if new_events:
                last_event_id = new_events[-1]["id"]
                for ev in new_events:
                    icon = "🔴" if ev["level"] == "error" else ("🟡" if ev["level"] == "warning" else "🟢")
                    lines.append(f"{icon} **[{ev['actor']}]** `{ev['event_type']}` — {ev['message']}")
                log_area.markdown("\n\n".join(lines[-14:]))
            run_now = db.get_run(run_id)
            if run_now:
                status_box.update(
                    label=f"{label}  •  State: {run_now['state']}  •  Agents: {run_now['agent_calls']}  •  MCP Calls: {run_now['tool_calls']}",
                    state="running",
                )
            time.sleep(0.35)

        thread.join()
        final_events = db.list_trace_events(run_id, after_id=last_event_id)
        for ev in final_events:
            icon = "🔴" if ev["level"] == "error" else ("🟡" if ev["level"] == "warning" else "🟢")
            lines.append(f"{icon} **[{ev['actor']}]** `{ev['event_type']}` — {ev['message']}")
        if lines:
            log_area.markdown("\n\n".join(lines[-18:]))

        if error_holder:
            status_box.update(label=f"Error: {error_holder[0]}", state="error")
            raise error_holder[0]

        snap = result_holder.get("snap") or db.get_full_run_snapshot(run_id)
        st_state = snap["state"] if snap else "UNKNOWN"
        status_box.update(
            label=f"Completed — State: {st_state} ({snap['agent_calls']} agents • {snap['tool_calls']} MCP calls • {snap['elapsed_ms']} ms)",
            state="complete" if st_state in ("COMPLETED", "AWAITING_APPROVAL", "REFUSED") else "error",
            expanded=False,
        )
        return snap


def launch_run(
    *,
    db: Database,
    question: str,
    confidence_threshold: float,
    max_revisions: int,
    llm_mode: str,
    ollama_model: str,
    groq_model: str,
    groq_api_key: Optional[str],
    faults: dict[str, bool],
) -> None:
    run_rec = db.create_run(
        question=question.strip(),
        confidence_threshold=float(confidence_threshold),
        max_revisions=int(max_revisions),
        fault_injection=faults,
        llm_provider_override=llm_mode,
    )
    rid = run_rec["run_id"]
    st.session_state["selected_run_id"] = rid
    eng = make_engine(
        ollama_model=ollama_model,
        groq_model=groq_model,
        groq_api_key=groq_api_key,
    )
    execute_with_live_ui(
        f"Executing workflow {rid}",
        rid,
        lambda: eng.execute(rid, start_from=WorkflowState.PLANNING),
    )
    st.rerun()


def state_pill_html(state: str) -> str:
    if state == "COMPLETED":
        cls = "pill-ok"
    elif state == "AWAITING_APPROVAL":
        cls = "pill-warn"
    elif state in ("FAILED", "REJECTED", "REFUSED"):
        cls = "pill-err"
    else:
        cls = "pill-dark"
    return f'<span class="pill {cls}">{esc(state)}</span>'


def render_fsm_bar(snap: dict[str, Any]) -> None:
    visited = set()
    for t in snap.get("transitions", []):
        visited.add(t["from_state"])
        visited.add(t["to_state"])
    cur = snap["state"]
    visited.add(cur)

    parts = []
    for idx, node in enumerate(FSM_ORDER):
        cls = "fsm-node"
        if node == cur:
            cls += " fsm-pause" if node == "AWAITING_APPROVAL" else (" fsm-done" if node == "COMPLETED" else " fsm-active")
        elif node in visited:
            cls += " fsm-done"
        parts.append(f'<span class="{cls}">{node}</span>')
        if idx < len(FSM_ORDER) - 1:
            parts.append('<span class="fsm-arrow">→</span>')
    if cur in ("REJECTED", "REFUSED", "FAILED"):
        parts.append('<span class="fsm-arrow">→</span>')
        parts.append(f'<span class="fsm-node fsm-bad">{cur}</span>')
    st.markdown(f'<div class="fsm-strip">{"".join(parts)}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Initialize Session State
# ---------------------------------------------------------------------------
for key, default in [
    ("selected_run_id", None),
    ("conf_thr", settings.confidence_threshold),
    ("max_rev", settings.max_revisions),
    ("sim_timeout", False),
    ("sim_malformed_mcp", False),
    ("sim_malformed_llm", False),
    ("sim_unrecoverable_llm", False),
]:
    if key not in st.session_state:
        st.session_state[key] = default

db = get_db()

# Optional Access Passcode Gate (CWE-306 defense when APP_PASSCODE is configured)
_configured_passcode = settings.app_passcode.strip()
if _configured_passcode and not st.session_state.get("authenticated"):
    st.markdown(
        """
        <div class="hero">
          <div>
            <div class="hero-title">Multi-Agent AI Research Review System</div>
            <div class="hero-sub">Protected Workspace — Enter your configured APP_PASSCODE to continue</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    entered = st.text_input("Access Passcode", type="password", key="login_passcode")
    if st.button("Sign In", type="primary"):
        if entered and hmac.compare_digest(entered, _configured_passcode):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("Invalid passcode.")
    st.stop()

# ---------------------------------------------------------------------------
# Dark Teal Sidebar (All Headings Explicitly Styled Crisp Aqua/White)
# ---------------------------------------------------------------------------
preset_to_run: Optional[dict[str, Any]] = None

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <h2>🧭 Research Review</h2>
          <p>Multi-Agent FSM • Genuine MCP • SQLite HITL</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-heading">LLM Provider & Models</div>', unsafe_allow_html=True)
    with st.expander("Configure Provider", expanded=True):
        groq_key_input = st.text_input(
            "Groq API Key (optional free tier)",
            type="password",
            value="",
            help="Leave blank to use your local .env key or run 100% locally via Ollama.",
        )
        effective_groq_key = groq_key_input.strip() or settings.groq_api_key.strip()
        probe = cached_probe(bool(effective_groq_key), effective_groq_key)

        ol_txt = f"Online ({len(probe['ollama_models'])})" if probe["ollama_available"] else "Offline"
        gq_txt = f"Ready ({len(probe['groq_models'])})" if probe.get("groq_reachable") else ("Set" if probe["groq_configured"] else "Not set")
        st.markdown(
            f"""
            <div class="status-row"><span>Local Ollama</span><b>{esc(ol_txt)}</b></div>
            <div class="status-row"><span>Groq Free Tier</span><b>{esc(gq_txt)}</b></div>
            <div class="status-row" style="border-bottom:none;"><span>Storage</span><b>SQLite WAL</b></div>
            """,
            unsafe_allow_html=True,
        )

        llm_mode = st.selectbox(
            "Provider Mode",
            options=["groq", "auto", "ollama", "fallback"],
            index=0 if probe.get("groq_reachable") else 1,
        )

        default_ollama_list = probe["ollama_models"] or [
            "qwen2.5:3b",
            "llama3.2:latest",
            "llama3.1:8b",
            "gemma2:2b",
            "Qwen3:1.7B",
            "qwen2.5-coder:7b",
        ]
        ol_idx = default_ollama_list.index(settings.ollama_model) if settings.ollama_model in default_ollama_list else 0
        selected_ollama_model = st.selectbox("Ollama Model", options=default_ollama_list, index=ol_idx)

        default_groq_list = probe.get("groq_models") or [
            "openai/gpt-oss-20b",
            "openai/gpt-oss-120b",
            "qwen/qwen3.8-27b",
        ]
        gq_idx = default_groq_list.index(settings.groq_model) if settings.groq_model in default_groq_list else 0
        selected_groq_model = st.selectbox("Groq Free Model", options=default_groq_list, index=gq_idx)

        if st.button("↻ Refresh Status", use_container_width=True):
            cached_probe.clear()
            st.rerun()

    st.markdown('<div class="sb-heading">Run Settings & Fault Tests</div>', unsafe_allow_html=True)
    with st.expander("Thresholds & Fault Injection", expanded=False):
        conf_thr = st.slider("Confidence Threshold", 0.10, 0.99, key="conf_thr", step=0.05)
        max_rev = st.number_input("Max Revision Cycles", min_value=0, max_value=5, key="max_rev", step=1)
        sim_timeout = st.checkbox("Simulate MCP Timeout", key="sim_timeout")
        sim_malformed_mcp = st.checkbox("Simulate Malformed MCP JSON", key="sim_malformed_mcp")
        sim_malformed_llm = st.checkbox("Simulate Malformed Agent JSON", key="sim_malformed_llm")
        sim_unrecoverable_llm = st.checkbox(
            "Unrecoverable JSON Fail",
            key="sim_unrecoverable_llm",
            disabled=not sim_malformed_llm,
        )

    st.markdown('<div class="sb-heading">One-Click Test Scenarios (A7)</div>', unsafe_allow_html=True)
    for preset in PRESETS:
        if st.button(f"▶  {preset['label']}", key=f"preset_{preset['id']}", use_container_width=True):
            preset_to_run = preset

    st.divider()
    rc1, rc2 = st.columns([3, 1])
    with rc1:
        st.markdown('<div class="sb-heading" style="margin-top:2px;">Persisted Runs (SQLite)</div>', unsafe_allow_html=True)
    with rc2:
        if st.button("↻", key="refresh_runs_btn", help="Reload runs from SQLite"):
            st.rerun()

    runs = db.list_runs(limit=25)
    if not runs:
        st.caption("No saved runs yet.")
    else:
        for r in runs:
            icon = (
                "⏸"
                if r["state"] == "AWAITING_APPROVAL"
                else ("✓" if r["state"] == "COMPLETED" else ("✕" if r["state"] in ("REFUSED", "REJECTED", "FAILED") else "●"))
            )
            short_q = r["question"][:28] + ("…" if len(r["question"]) > 28 else "")
            btype = "primary" if r["run_id"] == st.session_state["selected_run_id"] else "secondary"
            if st.button(
                f"{icon} {r['run_id']} • {r['state']}\n{short_q}",
                key=f"sel_{r['run_id']}",
                type=btype,
                use_container_width=True,
            ):
                st.session_state["selected_run_id"] = r["run_id"]
                st.rerun()


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div>
        <div class="hero-title">Multi-Agent AI Research Review System</div>
        <div class="hero-sub">Planner → Research → Critic → Report  •  Persistent Human-in-the-Loop  •  MCP Client-Server</div>
      </div>
      <div class="hero-badges">
        <span class="h-badge teal">LangGraph StateGraph</span>
        <span class="h-badge teal">ChromaDB + BM25 Hybrid RAG</span>
        <span class="h-badge">MCP stdio JSON-RPC 2.0</span>
        <span class="h-badge">6 PDFs / 28 Pages</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Chat Input (Primary Way to Ask Any Research Question)
# ---------------------------------------------------------------------------
chat_question = st.chat_input(
    "Ask an AI research question and press Enter (or click a Test Scenario in the sidebar)..."
)

if preset_to_run is not None:
    launch_run(
        db=db,
        question=preset_to_run["question"],
        confidence_threshold=preset_to_run["confidence_threshold"],
        max_revisions=preset_to_run["max_revisions"],
        llm_mode=llm_mode,
        ollama_model=selected_ollama_model,
        groq_model=selected_groq_model,
        groq_api_key=effective_groq_key or None,
        faults={
            "simulate_mcp_timeout": bool(preset_to_run["timeout"]),
            "simulate_malformed_mcp_response": bool(preset_to_run["malformed_mcp"]),
            "simulate_malformed_llm_output": bool(preset_to_run["malformed_llm"]),
            "simulate_unrecoverable_llm_failure": bool(preset_to_run["unrecoverable_llm"]),
        },
    )
elif chat_question:
    if len(chat_question.strip()) < 8:
        st.warning("Please enter a research question with at least 8 characters.")
    else:
        launch_run(
            db=db,
            question=chat_question.strip(),
            confidence_threshold=float(conf_thr),
            max_revisions=int(max_rev),
            llm_mode=llm_mode,
            ollama_model=selected_ollama_model,
            groq_model=selected_groq_model,
            groq_api_key=effective_groq_key or None,
            faults={
                "simulate_mcp_timeout": bool(sim_timeout),
                "simulate_malformed_mcp_response": bool(sim_malformed_mcp),
                "simulate_malformed_llm_output": bool(sim_malformed_llm),
                "simulate_unrecoverable_llm_failure": bool(sim_unrecoverable_llm and sim_malformed_llm),
            },
        )


# ---------------------------------------------------------------------------
# Active Run Summary, FSM Ribbon & KPIs
# ---------------------------------------------------------------------------
selected_id = st.session_state.get("selected_run_id")
snap = db.get_full_run_snapshot(selected_id) if selected_id else None

if snap:
    provs = ", ".join(snap.get("llm_providers_used") or []) or "initializing"
    st.markdown(
        f"""
        <div class="white-card">
          <div class="sec-label">Active Workflow Status</div>
          <span class="pill pill-dark">{esc(snap["run_id"])}</span>
          {state_pill_html(snap["state"])}
          <span class="pill pill-read">LLM: {esc(provs)}</span>
          <span class="pill">Threshold: {float(snap["confidence_threshold"]):.2f}</span>
          <h4 style="margin:8px 0 4px 0;color:#072C31;">{esc(snap['question'])}</h4>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_fsm_bar(snap)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Agent Calls", snap["agent_calls"])
    m2.metric("MCP Tool Calls", snap["tool_calls"])
    m3.metric("Revisions", f"{snap['revision_count']} / {snap['max_revisions']}")
    m4.metric(
        "Critic Confidence",
        f"{snap['critic']['confidence_score']:.2f}" if snap.get("critic") else "—",
        delta=(
            f"{snap['critic']['confidence_score'] - snap['confidence_threshold']:+.2f} vs threshold"
            if snap.get("critic")
            else None
        ),
    )
    m5.metric("Execution Time", f"{snap['elapsed_ms']:,} ms")

    # Show Final Answer prominently right on the main screen once drafted/completed!
    if snap.get("report"):
        rep_top = snap["report"]
        pub_done = bool(snap.get("reports"))
        top_cls = "pill-ok" if pub_done else "pill-warn"
        top_lbl = "FINAL PUBLISHED ANSWER" if pub_done else "DRAFT ANSWER (AWAITING PUBLISH APPROVAL)"
        st.markdown(
            f"""
            <div class="report-paper" style="margin-top:10px;">
              <span class="pill {top_cls}">{esc(top_lbl)}</span>
              <span class="pill pill-dark">Confidence: {float(rep_top["confidence_score"]):.2f} ({esc(rep_top["confidence_label"])})</span>
              <h4 style="margin:8px 0 4px 0;color:#072C31;">{esc(rep_top['title'])}</h4>
              <p style="margin:0;color:#0A2428;font-size:14px;line-height:1.55;">{esc(rep_top['executive_summary'])}</p>
              <p style="margin:8px 0 0 0;color:#2E5358;font-size:12px;">Open the <b>Final Report</b> tab below for full cited sections, comparison table, unresolved questions, and downloads.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # -----------------------------------------------------------------------
    # Persistent Human-in-the-Loop Approval Gate Panel
    # -----------------------------------------------------------------------
    pending_appr = next((a for a in snap.get("approvals", []) if a["status"] == "PENDING"), None)
    if snap["state"] == "AWAITING_APPROVAL" and pending_appr:
        gate = pending_appr["gate_type"]
        st.markdown(
            f"""
            <div class="hitl-box">
              <span class="pill pill-warn">HUMAN APPROVAL REQUIRED</span>
              <span class="pill pill-dark">{esc(gate)}</span>
              <span class="pill">{esc(pending_appr['approval_id'])}</span>
              <span style="font-size:12px;color:#92400E;font-weight:700;">Persisted in SQLite — survives server restart</span>
              <h4>{esc(pending_appr['reason'])}</h4>
              <p>{esc(pending_appr['summary'])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        conflicts = (pending_appr.get("evidence_snapshot") or {}).get("contradictions") or []
        if conflicts:
            for cf in conflicts:
                st.markdown(f"**⚠️ Contradiction Identified:** {cf['topic']}")
                cc1, cc2 = st.columns(2)
                with cc1:
                    st.markdown(
                        f'<div class="conflict-card"><span class="pill pill-err">Source A: {esc(cf["source_a"])}</span>'
                        f'<p style="margin:6px 0 0 0;font-size:13px;">{esc(cf["position_a"])}</p></div>',
                        unsafe_allow_html=True,
                    )
                with cc2:
                    st.markdown(
                        f'<div class="conflict-card"><span class="pill pill-err">Source B: {esc(cf["source_b"])}</span>'
                        f'<p style="margin:6px 0 0 0;font-size:13px;">{esc(cf["position_b"])}</p></div>',
                        unsafe_allow_html=True,
                    )
                st.caption(cf["explanation"])

        if gate == ApprovalGateType.PUBLISH_REPORT.value and snap.get("report"):
            st.info(
                f"Draft **'{snap['report']['title']}'** is shown above and in the **Final Report** tab. "
                "The MCP `save_research_report` write tool remains locked until you click Approve."
            )
        else:
            st.info(
                "No final answer has been drafted yet because **ReportAgent only runs after Critic PASS or human approval** (requirement A2/A4). "
                "Click **✓ Approve & Draft Report** below to generate the final answer, **↻ Request Changes** to revise, or **✕ Reject**."
            )

        reviewer_comment = st.text_input(
            "Reviewer Comment / Revision Instructions",
            key=f"comment_{pending_appr['approval_id']}",
            placeholder="Optional note or guidance if requesting changes...",
        )
        ab1, ab2, ab3 = st.columns(3)
        approve_label = "✓ Approve & Publish Report" if gate == "PUBLISH_REPORT" else "✓ Approve & Draft Report"
        decision_to_run: Optional[str] = None
        with ab1:
            if st.button(approve_label, type="primary", use_container_width=True, key=f"appr_{pending_appr['approval_id']}"):
                decision_to_run = "APPROVED"
        with ab2:
            if st.button("↻ Request Changes", use_container_width=True, key=f"chg_{pending_appr['approval_id']}"):
                decision_to_run = "CHANGES_REQUESTED"
        with ab3:
            if st.button("✕ Reject", use_container_width=True, key=f"rej_{pending_appr['approval_id']}"):
                decision_to_run = "REJECTED"

        if decision_to_run:
            eng = make_engine(
                ollama_model=selected_ollama_model,
                groq_model=selected_groq_model,
                groq_api_key=effective_groq_key or None,
            )
            execute_with_live_ui(
                f"Resuming {snap['run_id']} ({decision_to_run})",
                snap["run_id"],
                lambda: eng.submit_human_decision(
                    run_id=snap["run_id"],
                    approval_id=pending_appr["approval_id"],
                    decision=decision_to_run,
                    reviewer_comment=reviewer_comment,
                    wait=True,
                ),
            )
            st.rerun()


# ---------------------------------------------------------------------------
# Clean 7-Tab Interface (Covers Every Requirement A1–A11)
# ---------------------------------------------------------------------------
tab_plan, tab_evidence, tab_tools, tab_report, tab_trace, tab_mcp, tab_arch = st.tabs(
    [
        "Overview & Plan",
        "Evidence & Critic",
        "MCP Tool Calls",
        "Final Report",
        "Execution Trace",
        "MCP & KB Inspector",
        "Architecture Diagram",
    ]
)

with tab_plan:
    if not snap:
        st.markdown(
            """
            <div class="white-card">
              <div class="sec-label">Quick Start • All 5 Required Test Scenarios (A7)</div>
              <p style="margin:0 0 6px 0;color:#0A2428;">
                Click any <b>One-Click Test Scenario</b> in the dark-teal sidebar to run it immediately,
                or type your own question in the <b>chat box at the bottom</b>. Adjust confidence thresholds or
                fault-injection toggles under <b>Run Settings &amp; Fault Tests</b> in the sidebar.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.dataframe(
            [
                {
                    "Scenario": "1. Normal Research Request",
                    "Sample Question": "Compare hybrid retrieval strategies and evaluation metrics for production RAG systems, citing evidence on reranking and faithfulness.",
                    "Expected Outcome": "Critic PASS → PUBLISH_REPORT gate → Saved .md/.json",
                },
                {
                    "Scenario": "2. Conflicting Evidence (HITL)",
                    "Sample Question": "Do long-context frontier LLMs outperform chunked RAG pipelines for multi-document enterprise QA?",
                    "Expected Outcome": "DOC-05 vs DOC-06 conflict → CONFLICT_EVIDENCE gate",
                },
                {
                    "Scenario": "3. Unsupported Request",
                    "Sample Question": "What were the exact Q4 2025 stock prices and merger terms of QuantumFlux Dynamics Inc.?",
                    "Expected Outcome": "Safe REFUSED state (zero hallucinated facts)",
                },
                {
                    "Scenario": "4. MCP Failure & Recovery",
                    "Sample Question": "Explain how the Model Context Protocol (MCP) separates read and write tools and handles failure recovery.",
                    "Expected Outcome": "Timeout + corrupt JSON retried → recovers cleanly",
                },
                {
                    "Scenario": "5. Malformed Output Repair",
                    "Sample Question": "Summarize test-time compute scaling, Process Reward Models, and why bounded critique loops need iteration caps.",
                    "Expected Outcome": "Pydantic repair retry recovers valid CriticReview",
                },
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        if snap.get("refusal_reason"):
            st.error(f"**{snap['state']}:** {snap['refusal_reason']}")
        if snap.get("error_message"):
            st.error(f"**Error:** {snap['error_message']}")
        plan = snap.get("plan")
        if not plan:
            st.info("No plan recorded for this run yet.")
        else:
            scope_cls = "pill-ok" if plan["in_scope"] else "pill-err"
            tools_html = "".join(f'<span class="pill pill-read">{esc(t)}</span>' for t in plan.get("selected_tools", []))
            risks_html = "".join(f'<span class="pill pill-warn">Risk: {esc(rf)}</span>' for rf in plan.get("risk_flags", []))
            st.markdown(
                f"""
                <div class="white-card">
                  <div class="sec-label">Planner Agent Output</div>
                  <span class="pill {scope_cls}">In Scope: {"YES" if plan["in_scope"] else "NO"}</span>
                  {tools_html}{risks_html}
                  <p style="margin:8px 0 4px 0;"><b>Research Intent:</b> {esc(plan['research_intent'])}</p>
                  <p style="margin:0;color:#2E5358;"><b>Reasoning:</b> {esc(plan['reasoning_summary'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if plan.get("sub_tasks"):
                st.markdown("##### Sub-Tasks")
                st.dataframe(plan["sub_tasks"], use_container_width=True, hide_index=True)
            if plan.get("completion_criteria"):
                st.markdown("##### Completion Criteria")
                for cc in plan["completion_criteria"]:
                    st.markdown(f"- {cc}")

with tab_evidence:
    if not snap or (not snap.get("findings") and not snap.get("critic")):
        st.info("Run a research request to inspect cited evidence, Critic verification, and confidence scoring.")
    else:
        critic = snap.get("critic")
        findings = snap.get("findings")
        if critic:
            v = critic["verdict"]
            vcls = "pill-ok" if v == "PASS" else ("pill-warn" if v == "CONFLICT_ESCALATE" else "pill-err")
            st.markdown(
                f"""
                <div class="white-card">
                  <div class="sec-label">Independent Critic Audit</div>
                  <span class="pill {vcls}">Verdict: {esc(v)}</span>
                  <span class="pill pill-dark">Confidence: {float(critic["confidence_score"]):.2f}</span>
                  <span class="pill">Threshold: {float(snap["confidence_threshold"]):.2f}</span>
                  <span class="pill">Revision: {int(snap["revision_count"])}/{int(snap["max_revisions"])}</span>
                  <p style="margin:8px 0 0 0;"><b>Rationale:</b> {esc(critic['rationale'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(max(0.0, min(1.0, float(critic["confidence_score"]))))
            if critic.get("revision_instructions"):
                st.warning("**Revision Instructions:** " + " • ".join(critic["revision_instructions"]))
            if critic.get("contradictions_found"):
                st.error(f"**{len(critic['contradictions_found'])} Contradiction(s) Detected**")
                for cf in critic["contradictions_found"]:
                    st.markdown(f"- **{cf['topic']}** ({cf['severity']}): `{cf['source_a']}` vs `{cf['source_b']}` — {cf['explanation']}")

        if findings:
            st.markdown(f"**Documents Consulted:** {', '.join(findings.get('documents_consulted', [])) or 'None'}")
            st.caption(findings.get("summary", ""))
            audit_map = {a["claim_id"]: a for a in (critic.get("claim_audits", []) if critic else [])}
            for cl in findings.get("claims", []):
                aud = audit_map.get(cl["claim_id"])
                aud_badge = ""
                if aud:
                    ok = aud["supported"] and aud["citation_valid"]
                    aud_badge = f'<span class="pill {"pill-ok" if ok else "pill-err"}">{"✓ VERIFIED" if ok else "⚠ ISSUE"}</span>'
                cits_html = "".join(
                    f'<div class="quote-box"><b>[{esc(ct["doc_id"])} {esc(ct["section_id"])}, {esc(ct["page_range"])}]</b> '
                    f'<i>({esc(ct["stance"])})</i> — "{esc(ct["verbatim_quote"])}"</div>'
                    for ct in cl.get("citations", [])
                )
                issue_html = f'<p style="margin:6px 0 0 0;color:#7F1D1D;font-size:12px;">Critic note: {esc(aud["issue"])}</p>' if (aud and aud.get("issue")) else ""
                st.markdown(
                    f"""
                    <div class="white-card">
                      <span class="pill pill-dark">{esc(cl["claim_id"])}</span>
                      <span class="pill">{esc(str(cl["evidence_strength"]).upper())}</span>
                      {aud_badge}
                      <p style="margin:6px 0 4px 0;color:#0A2428;">{esc(cl["statement"])}</p>
                      {cits_html}
                      {issue_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if findings.get("missing_information"):
                st.markdown("##### Missing Information & Knowledge Gaps")
                for m in findings["missing_information"]:
                    st.markdown(f"- {m}")

with tab_tools:
    if not snap or not snap.get("tool_calls_log"):
        st.info("No MCP tool calls recorded yet for the selected run.")
    else:
        reads = sum(1 for t in snap["tool_calls_log"] if t["access_mode"] == "READ")
        writes = sum(1 for t in snap["tool_calls_log"] if t["access_mode"] == "WRITE")
        st.markdown(
            f'<span class="pill pill-read">READ Calls: {reads} (Parallel)</span>'
            f'<span class="pill pill-write">WRITE Calls: {writes} (Serialized)</span>',
            unsafe_allow_html=True,
        )
        st.dataframe(
            [
                {
                    "#": i + 1,
                    "Agent": tc["agent_name"],
                    "MCP Tool": tc["tool_name"],
                    "Access": tc["access_mode"],
                    "Attempt": tc["attempt"],
                    "Status": tc["status"],
                    "Latency (ms)": tc["latency_ms"],
                    "Arguments": json.dumps(tc["arguments"]),
                    "Error": tc.get("error_message") or "",
                }
                for i, tc in enumerate(snap["tool_calls_log"])
            ],
            use_container_width=True,
            hide_index=True,
        )
        for i, tc in enumerate(snap["tool_calls_log"], start=1):
            label = f"#{i}  {tc['tool_name']}  [{tc['access_mode']}]  •  {tc['status']}  •  attempt {tc['attempt']}  •  {tc['latency_ms']} ms"
            with st.expander(label):
                st.json(tc["arguments"])
                if tc.get("error_message"):
                    st.error(tc["error_message"])
                if tc.get("result_preview"):
                    st.code(tc["result_preview"], language="json")

with tab_report:
    if not snap or not snap.get("report"):
        st.info("Report Agent drafts the final brief ONLY after Critic PASS (or human escalation approval).")
    else:
        rep = snap["report"]
        published = bool(snap.get("reports"))
        pub_cls = "pill-ok" if published else "pill-warn"
        pub_lbl = "PUBLISHED & SAVED VIA MCP" if published else "DRAFT — AWAITING PUBLISH APPROVAL"
        st.markdown(
            f"""
            <div class="report-paper">
              <span class="pill {pub_cls}">{esc(pub_lbl)}</span>
              <span class="pill pill-dark">Confidence: {float(rep["confidence_score"]):.2f} ({esc(rep["confidence_label"])})</span>
              <h2 style="margin:8px 0 4px 0;color:#0B3B40;">{esc(rep['title'])}</h2>
              <p style="margin:0;color:#2E5358;font-size:13px;">{esc(rep['verdict_basis'])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="sec-label">Executive Summary</div>', unsafe_allow_html=True)
        st.markdown(rep["executive_summary"])
        for sec in rep.get("sections", []):
            st.markdown(f"#### {sec['heading']}")
            st.markdown(sec["content"])
            if sec.get("citations_used"):
                st.caption("Citations: " + " | ".join(sec["citations_used"]))
        if rep.get("evidence_comparison"):
            st.markdown("#### Evidence Comparison")
            st.dataframe(rep["evidence_comparison"], use_container_width=True, hide_index=True)
        if rep.get("contradictions_and_caveats"):
            st.markdown("#### Contradictions & Caveats")
            for item in rep["contradictions_and_caveats"]:
                st.markdown(f"- {item}")
        if rep.get("unresolved_questions"):
            st.markdown("#### Unresolved Questions")
            for item in rep["unresolved_questions"]:
                st.markdown(f"- {item}")
        if rep.get("references"):
            st.markdown("#### References")
            for ref in rep["references"]:
                st.markdown(f"- {ref}")

        if published:
            rep_meta = snap["reports"][0]
            md_path = Path(rep_meta["file_path_md"])
            json_path = Path(rep_meta["file_path_json"])
            dc1, dc2 = st.columns(2)
            with dc1:
                if md_path.exists():
                    st.download_button(
                        "⬇ Download Report (.md)",
                        data=md_path.read_text(encoding="utf-8"),
                        file_name=f"{snap['run_id']}_research_report.md",
                        mime="text/markdown",
                        type="primary",
                        use_container_width=True,
                    )
            with dc2:
                if json_path.exists():
                    st.download_button(
                        "⬇ Download Report (.json)",
                        data=json_path.read_text(encoding="utf-8"),
                        file_name=f"{snap['run_id']}_research_report.json",
                        mime="application/json",
                        use_container_width=True,
                    )

with tab_trace:
    if not snap:
        st.info("No execution trace available yet.")
    else:
        st.markdown('<div class="sec-label">State Machine Transitions</div>', unsafe_allow_html=True)
        st.dataframe(snap.get("transitions", []), use_container_width=True, hide_index=True)
        st.markdown('<div class="sec-label" style="margin-top:12px;">Chronological Execution Log</div>', unsafe_allow_html=True)
        for ev in snap.get("trace_events", []):
            icon = "🔴" if ev["level"] == "error" else ("🟡" if ev["level"] == "warning" else "🟢")
            ts = (ev.get("timestamp") or "")[11:19]
            st.markdown(f"`{ts}` {icon} **[{ev['actor']}]** `{ev['event_type']}` — {ev['message']}")
        if snap.get("approvals"):
            st.markdown('<div class="sec-label" style="margin-top:12px;">Human Approval Audit History</div>', unsafe_allow_html=True)
            st.dataframe(
                [
                    {
                        "Approval ID": a["approval_id"],
                        "Gate": a["gate_type"],
                        "Status": a["status"],
                        "Reviewer Comment": a.get("reviewer_comment") or "",
                        "Decided At": a.get("decided_at") or "pending",
                    }
                    for a in snap["approvals"]
                ],
                use_container_width=True,
                hide_index=True,
            )

with tab_mcp:
    st.markdown('<div class="sec-label">Live stdio JSON-RPC 2.0 Discovery</div>', unsafe_allow_html=True)
    st.caption("Spawns `mcp_server/server.py`, calls `list_tools()`, and queries the 6-PDF / 28-page knowledge base over MCP.")
    if st.button("🔌 Connect & Inspect Live MCP Server + KB", key="btn_inspect_mcp", type="primary"):
        st.session_state["mcp_inspector_loaded"] = True
        cached_mcp_and_kb.clear()

    if st.session_state.get("mcp_inspector_loaded"):
        try:
            with st.spinner("Discovering tools over MCP stdio JSON-RPC 2.0..."):
                tools, kb = cached_mcp_and_kb()
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"##### Discovered MCP Tools ({len(tools)})")
                for t in tools:
                    mode_cls = "pill-read" if t["access_mode"] == "READ" else "pill-write"
                    with st.expander(f"{t['name']}  [{t['access_mode']}]"):
                        st.markdown(f'<span class="pill {mode_cls}">{esc(t["access_mode"])}</span> {esc(t["description"])}', unsafe_allow_html=True)
                        st.json(t["input_schema"])
            with col_b:
                st.markdown(f"##### PDF Knowledge Base ({kb['document_count']} Docs / {kb['total_pages']} Pages)")
                st.dataframe(
                    [
                        {
                            "Doc ID": d["doc_id"],
                            "Title": d["title"],
                            "Year": d["year"],
                            "Pages": d["page_count"],
                            "Sections": d["section_count"],
                        }
                        for d in kb["documents"]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
        except Exception as exc:
            st.error(f"MCP discovery error: {exc}")

with tab_arch:
    st.markdown('<div class="sec-label">System Architecture & Data Flows</div>', unsafe_allow_html=True)
    png_path = BASE_DIR / "docs" / "architecture_diagram.png"
    pdf_path = BASE_DIR / "docs" / "architecture_diagram.pdf"
    svg_path = BASE_DIR / "docs" / "architecture_diagram.svg"
    if png_path.exists():
        st.image(str(png_path), use_container_width=True)
    da1, da2, da3 = st.columns(3)
    with da1:
        if png_path.exists():
            st.download_button("⬇ Download PNG", png_path.read_bytes(), "architecture_diagram.png", "image/png", use_container_width=True)
    with da2:
        if svg_path.exists():
            st.download_button("⬇ Download SVG", svg_path.read_bytes(), "architecture_diagram.svg", "image/svg+xml", use_container_width=True)
    with da3:
        if pdf_path.exists():
            st.download_button("⬇ Download PDF", pdf_path.read_bytes(), "architecture_diagram.pdf", "application/pdf", use_container_width=True)
