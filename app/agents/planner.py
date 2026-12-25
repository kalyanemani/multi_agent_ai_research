"""Planner Agent: Decomposes research request, selects MCP tools, checks scope, sets completion criteria."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from app.agents.base import run_structured_agent
from app.core.schemas import PlanOutput, SubTask
from app.llm.client import LLMClient
from app.storage.db import Database


PLANNER_SYSTEM_PROMPT = """You are the Planner Agent in a multi-agent AI Research Review System.
Your job:
1. Analyze the user's research question carefully.
2. Check if the question falls inside the scope of the local AI Research Knowledge Base (summaries of available documents are provided). If the request asks for private company financials, stock prices, medical clinical trials, live news, or unrelated non-AI topics NOT in the KB, set in_scope=false and explain refusal_reason clearly.
3. If in_scope=true, decompose the question into 1 to 3 concise, non-redundant sub_tasks. Avoid unnecessary calls.
4. Select appropriate read-only MCP tools (list_knowledge_base_documents, search_knowledge_base, get_document_section).
5. Define measurable completion_criteria and flag any risk_flags (e.g. "possible_conflicting_sources").

Return ONLY a valid JSON object matching this exact structure:
{
  "in_scope": true,
  "refusal_reason": "",
  "research_intent": "string",
  "sub_tasks": [
    {
      "id": "T1",
      "objective": "string",
      "search_query": "short keyword query",
      "recommended_tool": "search_knowledge_base",
      "completion_criterion": "string"
    }
  ],
  "selected_tools": ["search_knowledge_base", "get_document_section"],
  "completion_criteria": ["string"],
  "risk_flags": ["string"],
  "reasoning_summary": "string"
}
"""


OUT_OF_SCOPE_KEYWORDS = [
    "stock price", "share price", "ticker", "nasdaq", "merger", "q4 202", "q3 202",
    "revenue", "earnings", "bitcoin price", "weather in", "flight ticket", "recipe for",
    "clinical trial", "phase iii", "dosage", "prescription", "drug xz", "football score",
    "quantumflux", "president election", "movie release", "horoscope", "crypto price",
]

AI_SCOPE_KEYWORDS = [
    "rag", "retrieval", "bm25", "embedding", "rerank", "chunk", "ragas", "faithfulness",
    "citation", "hallucination", "chain-of-thought", "cot", "reasoning", "tree-of-thoughts",
    "self-consistency", "test-time", "prm", "reward model", "reflection", "transformer",
    "attention", "kv cache", "gqa", "mqa", "flashattention", "rope", "yarn", "long-context",
    "long context", "lost in the middle", "context window", "agent", "react", "mcp",
    "model context protocol", "json-rpc", "stdio", "tool", "human-in-the-loop", "hitl",
    "state machine", "retry", "timeout", "enterprise qa", "llm", "language model", "ai",
]


def _is_obviously_out_of_scope(question: str) -> tuple[bool, str]:
    q = question.lower()
    if any(k in q for k in OUT_OF_SCOPE_KEYWORDS):
        return (
            True,
            "Question requests out-of-scope real-time, financial, clinical, or private entity data not present in the local AI Research Knowledge Base.",
        )
    if not any(k in q for k in AI_SCOPE_KEYWORDS):
        return (
            True,
            "Question does not match any topics covered by the indexed AI research papers (RAG, reasoning/test-time compute, long-context attention, agentic MCP systems, enterprise QA comparisons).",
        )
    return False, ""


def _build_fallback_plan(
    question: str,
    kb_docs: list[dict[str, Any]],
    reviewer_feedback: list[str],
) -> str:
    q_low = question.lower()
    oos, reason = _is_obviously_out_of_scope(question)
    if oos:
        return json.dumps(
            {
                "in_scope": False,
                "refusal_reason": reason,
                "research_intent": "Verify scope and safely refuse unsupported request.",
                "sub_tasks": [],
                "selected_tools": ["list_knowledge_base_documents"],
                "completion_criteria": ["Confirm absence of relevant documents and emit safe refusal."],
                "risk_flags": ["out_of_scope_request"],
                "reasoning_summary": f"Catalog check across {len(kb_docs)} AI research PDFs shows no document covering this request.",
            }
        )

    sub_tasks: list[dict[str, Any]] = []
    risk_flags: list[str] = []

    if ("long" in q_low and "context" in q_low) or ("enterprise" in q_low and "rag" in q_low) or ("vs" in q_low and "rag" in q_low) or ("outperform" in q_low):
        risk_flags.append("possible_conflicting_sources")
        sub_tasks.append(
            {
                "id": "T1",
                "objective": "Retrieve comparative enterprise QA benchmark evidence favoring long-context prompting.",
                "search_query": "long-context frontier LLM outperform chunked RAG enterprise QA F1",
                "recommended_tool": "search_knowledge_base",
                "completion_criterion": "Locate benchmark metrics and limitations from Study A (DOC-05).",
            }
        )
        sub_tasks.append(
            {
                "id": "T2",
                "objective": "Retrieve comparative enterprise QA benchmark evidence favoring hybrid RAG.",
                "search_query": "chunked hybrid RAG outperforms long-context faithfulness cost TTFT",
                "recommended_tool": "search_knowledge_base",
                "completion_criterion": "Locate benchmark metrics and contradiction critique from Study B (DOC-06).",
            }
        )
        sub_tasks.append(
            {
                "id": "T3",
                "objective": "Retrieve underlying Transformer long-context degradation evidence.",
                "search_query": "lost in the middle long context degradation multi-hop 32k",
                "recommended_tool": "search_knowledge_base",
                "completion_criterion": "Explain positional decay mechanism relevant to conflicting claims.",
            }
        )
    else:
        # Clean keyword query extraction
        words = re.findall(r"[a-zA-Z0-9\-]+", q_low)
        stop = {"what", "when", "where", "which", "that", "this", "with", "from", "have", "compare", "explain", "describe", "citing", "evidence", "about", "does", "should", "their"}
        core = [w for w in words if len(w) >= 3 and w not in stop]
        q_primary = " ".join(core[:8]) or question[:80]
        sub_tasks.append(
            {
                "id": "T1",
                "objective": "Search local AI research corpus for primary empirical findings and architectures.",
                "search_query": q_primary,
                "recommended_tool": "search_knowledge_base",
                "completion_criterion": "Retrieve >=2 relevant sections with verifiable citations.",
            }
        )
        if any(w in q_low for w in ["metric", "evaluat", "faithfulness", "ragas", "rerank", "hybrid"]):
            sub_tasks.append(
                {
                    "id": "T2",
                    "objective": "Retrieve evaluation metrics, reranking gains, and citation faithfulness targets.",
                    "search_query": "hybrid retrieval BM25 RRF reranking RAGAS faithfulness citation accuracy",
                    "recommended_tool": "search_knowledge_base",
                    "completion_criterion": "Collect quantitative metrics table and known limitations.",
                }
            )
        elif any(w in q_low for w in ["mcp", "tool", "agent", "approval", "retry", "hitl", "protocol"]):
            sub_tasks.append(
                {
                    "id": "T2",
                    "objective": "Retrieve MCP architecture, read/write separation, and failure recovery practices.",
                    "search_query": "MCP JSON-RPC stdio read write approval gating timeout retry",
                    "recommended_tool": "search_knowledge_base",
                    "completion_criterion": "Capture protocol layers and defense-in-depth requirements.",
                }
            )
        elif any(w in q_low for w in ["reason", "cot", "chain", "compute", "prm", "tree", "reflexion"]):
            sub_tasks.append(
                {
                    "id": "T2",
                    "objective": "Retrieve test-time compute scaling, PRMs, and bounded critique-loop tradeoffs.",
                    "search_query": "test-time compute PRM self-consistency tree-of-thoughts revision caps",
                    "recommended_tool": "search_knowledge_base",
                    "completion_criterion": "Collect comparison across reasoning paradigms.",
                }
            )
        else:
            sub_tasks.append(
                {
                    "id": "T2",
                    "objective": "Cross-check methodological caveats, tradeoffs, and competing findings.",
                    "search_query": q_primary + " limitations caveats tradeoffs",
                    "recommended_tool": "search_knowledge_base",
                    "completion_criterion": "Verify no contradictions or unsupported leaps exist.",
                }
            )

    if reviewer_feedback:
        sub_tasks.append(
            {
                "id": f"T{len(sub_tasks) + 1}",
                "objective": f"Address human reviewer feedback: {reviewer_feedback[-1][:120]}",
                "search_query": " ".join(re.findall(r"[a-zA-Z0-9\-]+", reviewer_feedback[-1].lower())[:6]) or "limitations comparison",
                "recommended_tool": "search_knowledge_base",
                "completion_criterion": "Explicitly incorporate reviewer-requested evidence checks.",
            }
        )

    plan = PlanOutput(
        in_scope=True,
        refusal_reason="",
        research_intent=f"Gather grounded, cited evidence from the local AI KB to answer: {question[:140]}",
        sub_tasks=[SubTask(**st) for st in sub_tasks[:4]],
        selected_tools=["search_knowledge_base", "get_document_section"],
        completion_criteria=[
            "Every major claim references a verbatim quote with doc_id, section_id, and page_range.",
            "Any contradicting benchmark claims across documents are explicitly surfaced for Critic review.",
            "Unsupported or absent information is recorded under missing_information rather than guessed.",
        ],
        risk_flags=risk_flags,
        reasoning_summary=(
            f"Decomposed request into {len(sub_tasks[:4])} targeted sub-tasks using read-only MCP tools "
            f"to avoid unnecessary calls across {len(kb_docs)} indexed PDFs."
        ),
    )
    return plan.model_dump_json()


class PlannerAgent:
    name = "PlannerAgent"

    def __init__(self, db: Database, llm: LLMClient):
        self.db = db
        self.llm = llm

    async def plan(
        self,
        *,
        run_id: str,
        question: str,
        kb_docs: list[dict[str, Any]],
        reviewer_feedback: Optional[list[str]] = None,
        provider_override: Optional[str] = None,
    ) -> PlanOutput:
        feedback = reviewer_feedback or []
        catalog_text = "\n".join(
            f"- {d['doc_id']}: {d['title']} ({d['page_count']} pages; topics: {', '.join(d['topics'][:6])})"
            for d in kb_docs
        )
        fb_text = ("\nReviewer feedback to address:\n" + "\n".join(f"- {f}" for f in feedback)) if feedback else ""
        user_prompt = (
            f"Research Question: {question}\n\n"
            f"Available Local PDF Knowledge Base ({len(kb_docs)} documents):\n{catalog_text}\n"
            f"{fb_text}\n\n"
            "Produce your validated JSON PlanOutput."
        )
        plan, _ = await run_structured_agent(
            agent_name=self.name,
            run_id=run_id,
            db=self.db,
            llm=self.llm,
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            output_schema=PlanOutput,
            fallback_fn=lambda: _build_fallback_plan(question, kb_docs, feedback),
            provider_override=provider_override,
        )

        # Deterministic scope guardrail: prevent hallucinations on clearly out-of-scope private/financial requests
        oos, oos_reason = _is_obviously_out_of_scope(question)
        if oos and plan.in_scope:
            self.db.add_trace(
                run_id,
                event_type="scope_guardrail",
                actor=self.name,
                level="warning",
                message="Scope guardrail overrode LLM plan: request clearly outside local AI KB.",
                payload={"reason": oos_reason},
            )
            plan = plan.model_copy(update={"in_scope": False, "refusal_reason": oos_reason, "sub_tasks": []})

        return plan
