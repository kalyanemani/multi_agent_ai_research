"""Report Agent: Produces final structured research brief ONLY after Critic passes (or human approves)."""
from __future__ import annotations

import json
from typing import Any, Optional

from app.agents.base import run_structured_agent
from app.core.schemas import CriticReview, FinalReport, ReportSection, ResearchFindings
from app.llm.client import LLMClient
from app.storage.db import Database


REPORTER_SYSTEM_PROMPT = """You are the Report Agent in a multi-agent AI Research Review System.
You may ONLY synthesize evidence that has already been gathered by the Research Agent and audited by the Critic Agent.
Produce a concise, authoritative, publication-ready research brief in strict JSON with:
- Inline citations formatted as [DOC-ID SEC-ID, p.X]
- Explicit confidence_score & confidence_label ("HIGH", "MEDIUM", "LOW")
- Clear evidence_comparison table rows
- Contradictions, caveats, and unresolved_questions
- Complete references list

Return ONLY valid JSON matching:
{
  "title": "string",
  "question": "string",
  "executive_summary": "string",
  "confidence_score": 0.85,
  "confidence_label": "HIGH",
  "verdict_basis": "string",
  "sections": [{"heading": "string", "content": "string", "citations_used": ["DOC-01 SEC-1.2"]}],
  "evidence_comparison": [{"Source": "DOC-01", "Key Claim": "...", "Strength": "strong"}],
  "contradictions_and_caveats": ["string"],
  "unresolved_questions": ["string"],
  "references": ["string"]
}
"""


def _confidence_label(score: float) -> str:
    if score >= 0.78:
        return "HIGH"
    if score >= 0.55:
        return "MEDIUM"
    return "LOW"


def _build_fallback_report(
    question: str,
    findings: ResearchFindings,
    critic: CriticReview,
    human_override_note: str = "",
) -> str:
    refs: list[str] = []
    comparison: list[dict[str, str]] = []
    evidence_bullets: list[str] = []
    cits_used: list[str] = []

    for c in findings.claims:
        cit_tags = [f"{cit.doc_id} {cit.section_id}, {cit.page_range}" for cit in c.citations]
        tag_str = ", ".join(cit_tags) if cit_tags else "no-citation"
        cits_used.extend(cit_tags)
        evidence_bullets.append(f"- **{c.claim_id}:** {c.statement} *[{tag_str}]*")
        for cit in c.citations:
            ref_entry = f"{cit.doc_id}: {cit.doc_title} — {cit.section_title} ({cit.page_range})"
            if ref_entry not in refs:
                refs.append(ref_entry)
        comparison.append(
            {
                "Claim": c.claim_id,
                "Source": tag_str,
                "Evidence Strength": c.evidence_strength.upper(),
                "Stance": (c.citations[0].stance if c.citations else "unknown"),
            }
        )

    conflicts_text = [
        f"**{cf.topic}** ({cf.severity.upper()}): {cf.position_a} [{cf.source_a}] vs. {cf.position_b} [{cf.source_b}]. {cf.explanation}"
        for cf in (critic.contradictions_found or findings.conflicts_observed)
    ]

    basis = f"Critic verdict: {critic.verdict} (confidence {critic.confidence_score:.2f})"
    if human_override_note:
        basis += f" | Human review authorization: {human_override_note}"

    sections = [
        ReportSection(
            heading="Key Evidence-Backed Findings",
            content="\n".join(evidence_bullets) if evidence_bullets else "No verified claims available.",
            citations_used=sorted(set(cits_used)),
        ),
        ReportSection(
            heading="Synthesis & Practical Guidance",
            content=(
                findings.summary
                + (" Because credible benchmark sources in the local corpus directly disagree, production teams should evaluate hybrid RAG vs. long-context prompting on their own domain corpus, noise level, latency SLA, and citation-audit requirements rather than assuming a universal winner." if conflicts_text else " Cross-document evidence aligns consistently across the consulted papers, supporting incremental adoption with automated faithfulness checks and bounded agent iteration budgets.")
            ),
            citations_used=sorted(set(cits_used[:6])),
        ),
        ReportSection(
            heading="Critic Audit Summary",
            content=critic.rationale,
            citations_used=[],
        ),
    ]

    report = FinalReport(
        title=f"Research Brief: {question[:72]}{'...' if len(question) > 72 else ''}",
        question=question,
        executive_summary=(
            f"This review synthesizes {len(findings.claims)} verified claims from "
            f"{len(findings.documents_consulted)} local AI research PDFs "
            f"({', '.join(findings.documents_consulted)}). {findings.summary}"
        ),
        confidence_score=critic.confidence_score,
        confidence_label=_confidence_label(critic.confidence_score),  # type: ignore[arg-type]
        verdict_basis=basis,
        sections=sections,
        evidence_comparison=comparison,
        contradictions_and_caveats=conflicts_text + [
            "This report is strictly grounded in the local 6-document (28-page) AI Research KB and avoids external parametric claims."
        ],
        unresolved_questions=list(dict.fromkeys(critic.missing_evidence_gaps + findings.missing_information)),
        references=refs,
    )
    return report.model_dump_json()


class ReportAgent:
    name = "ReportAgent"

    def __init__(self, db: Database, llm: LLMClient):
        self.db = db
        self.llm = llm

    async def draft(
        self,
        *,
        run_id: str,
        question: str,
        findings: ResearchFindings,
        critic: CriticReview,
        human_override_note: str = "",
        provider_override: Optional[str] = None,
    ) -> FinalReport:
        user_prompt = (
            f"Research Question: {question}\n"
            f"Critic Verdict: {critic.verdict} (confidence={critic.confidence_score:.2f})\n"
            f"Human Authorization Note: {human_override_note or 'None (Critic passed cleanly)'}\n\n"
            f"Verified Findings JSON:\n{findings.model_dump_json(indent=2)[:4500]}\n\n"
            f"Critic Review JSON:\n{critic.model_dump_json(indent=2)[:2000]}\n\n"
            "Draft the structured FinalReport JSON."
        )
        report, _ = await run_structured_agent(
            agent_name=self.name,
            run_id=run_id,
            db=self.db,
            llm=self.llm,
            system_prompt=REPORTER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            output_schema=FinalReport,
            fallback_fn=lambda: _build_fallback_report(question, findings, critic, human_override_note),
            provider_override=provider_override,
        )
        # Always anchor final confidence to Critic's audited score (prevent Reporter inflation)
        report = report.model_copy(
            update={
                "question": question,
                "confidence_score": critic.confidence_score,
                "confidence_label": _confidence_label(critic.confidence_score),
            }
        )
        return report
