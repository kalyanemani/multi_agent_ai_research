"""Critic Agent: Audits every claim against cited evidence, detects contradictions & hallucinations."""
from __future__ import annotations

import json
import re
from typing import Any, Optional

from app.agents.base import run_structured_agent
from app.core.concurrency import audit_claim_worker, run_cpu_parallel
from app.core.schemas import (
    ClaimAudit,
    CriticReview,
    EvidenceConflict,
    ResearchFindings,
)
from app.llm.client import LLMClient
from app.storage.db import Database


CRITIC_SYSTEM_PROMPT = """You are the independent Critic Agent in a multi-agent AI Research Review System.
Your job is rigorous epistemic verification — NEVER rubber-stamp weak work:
1. Check every claim against the actual retrieved PDF section text.
2. Flag any claim whose citation does not exist in retrieved sections or whose quote/meaning is unsupported.
3. Identify direct contradictions across credible sources (set verdict="CONFLICT_ESCALATE" for high-severity contradictions).
4. If evidence is absent/insufficient for the question, set verdict="REFUSE_UNSUPPORTED" and confidence_score <= 0.25.
5. If claims have fixable gaps/citation issues, set verdict="REVISE" and list concrete revision_instructions.
6. Set verdict="PASS" ONLY when claims are grounded, citations valid, no unresolved high-severity contradictions exist, and confidence meets the quality bar.

Return ONLY valid JSON matching:
{
  "verdict": "PASS" | "REVISE" | "CONFLICT_ESCALATE" | "REFUSE_UNSUPPORTED",
  "confidence_score": 0.85,
  "claim_audits": [
    {"claim_id": "C1", "supported": true, "citation_valid": true, "issue": ""}
  ],
  "contradictions_found": [],
  "unsupported_claims": [],
  "missing_evidence_gaps": [],
  "revision_instructions": [],
  "rationale": "string"
}
"""


def _deterministic_citation_audit(
    findings: ResearchFindings,
    retrieved_sections: list[dict[str, Any]],
    *,
    use_multiprocess: bool = True,
) -> tuple[list[ClaimAudit], list[str], dict[str, Any]]:
    sec_texts = {
        f"{s['doc_id'].upper()}:{s['section_id'].upper()}": s["content"]
        for s in retrieved_sections
    }
    work_items = [
        {
            "claim_id": claim.claim_id,
            "citations": [cit.model_dump() for cit in claim.citations],
            "sec_texts": sec_texts,
        }
        for claim in findings.claims
    ]
    if use_multiprocess and len(work_items) > 1:
        raw_audits, mp_stats = run_cpu_parallel(audit_claim_worker, work_items)
    else:
        raw_audits = [audit_claim_worker(item) for item in work_items]
        mp_stats = {"executor": "inline", "workers": 1, "items": len(work_items), "wall_ms": 0, "distinct_pids": 1}

    audits: list[ClaimAudit] = []
    unsupported: list[str] = []
    for r in raw_audits:
        aud = ClaimAudit(
            claim_id=r["claim_id"],
            supported=bool(r["supported"]),
            citation_valid=bool(r["citation_valid"]),
            issue=str(r.get("issue", "")),
        )
        if not aud.supported:
            unsupported.append(aud.claim_id)
        audits.append(aud)
    return audits, unsupported, mp_stats


def _build_fallback_critic(
    question: str,
    findings: ResearchFindings,
    retrieved_sections: list[dict[str, Any]],
    confidence_threshold: float,
) -> str:
    audits, unsupported, _ = _deterministic_citation_audit(findings, retrieved_sections, use_multiprocess=False)
    conflicts: list[EvidenceConflict] = list(findings.conflicts_observed)

    if not findings.has_sufficient_evidence or len(findings.claims) == 0:
        return CriticReview(
            verdict="REFUSE_UNSUPPORTED",
            confidence_score=0.12,
            claim_audits=audits,
            contradictions_found=[],
            unsupported_claims=unsupported,
            missing_evidence_gaps=findings.missing_information or ["No grounded evidence found in local PDF corpus."],
            revision_instructions=[],
            rationale="Insufficient local KB evidence to support answering this question without hallucination. Recommend safe refusal.",
        ).model_dump_json()

    supported_ratio = (len(findings.claims) - len(unsupported)) / max(1, len(findings.claims))
    source_diversity_bonus = min(0.12, 0.04 * len(set(findings.documents_consulted)))
    raw_conf = 0.58 + 0.30 * supported_ratio + source_diversity_bonus
    if conflicts:
        raw_conf = min(raw_conf, 0.56)
    confidence = round(max(0.05, min(0.95, raw_conf)), 2)

    if conflicts:
        return CriticReview(
            verdict="CONFLICT_ESCALATE",
            confidence_score=confidence,
            claim_audits=audits,
            contradictions_found=conflicts,
            unsupported_claims=unsupported,
            missing_evidence_gaps=findings.missing_information,
            revision_instructions=[
                "Do not assert a single winning architecture without human adjudication of conflicting benchmark evidence."
            ],
            rationale=(
                f"Detected {len(conflicts)} high-severity contradiction(s) across credible KB documents "
                f"({conflicts[0].source_a} vs. {conflicts[0].source_b}). Confidence capped at {confidence:.2f}; "
                "escalating to mandatory human-in-the-loop approval."
            ),
        ).model_dump_json()

    if unsupported or supported_ratio < 0.75:
        return CriticReview(
            verdict="REVISE",
            confidence_score=round(min(confidence, confidence_threshold - 0.08), 2),
            claim_audits=audits,
            contradictions_found=[],
            unsupported_claims=unsupported,
            missing_evidence_gaps=["Some claims lack verifiable verbatim citations from retrieved PDF sections."],
            revision_instructions=[
                f"Re-verify and provide exact verbatim quotes for unsupported claim(s): {', '.join(unsupported) or 'all claims'}."
            ],
            rationale=f"Only {supported_ratio:.0%} of claims passed citation verification; returning for targeted revision.",
        ).model_dump_json()

    return CriticReview(
        verdict="PASS" if confidence >= confidence_threshold else "REVISE",
        confidence_score=confidence,
        claim_audits=audits,
        contradictions_found=[],
        unsupported_claims=[],
        missing_evidence_gaps=findings.missing_information,
        revision_instructions=(
            [] if confidence >= confidence_threshold else ["Gather one additional corroborating section to raise confidence."]
        ),
        rationale=(
            f"All {len(findings.claims)} claims verified against {len(findings.documents_consulted)} PDF source(s) "
            f"with zero unresolved contradictions. Computed evidence confidence: {confidence:.2f} "
            f"(threshold: {confidence_threshold:.2f})."
        ),
    ).model_dump_json()


class CriticAgent:
    name = "CriticAgent"

    def __init__(self, db: Database, llm: LLMClient):
        self.db = db
        self.llm = llm

    async def review(
        self,
        *,
        run_id: str,
        question: str,
        findings: ResearchFindings,
        retrieved_sections: list[dict[str, Any]],
        confidence_threshold: float,
        revision_count: int,
        inject_malformed_once: bool = False,
        unrecoverable_malformed: bool = False,
        provider_override: Optional[str] = None,
    ) -> CriticReview:
        source_index = "\n\n".join(
            f"=== {s['doc_id']}:{s['section_id']} ({s['page_range']}) tags={s.get('stance_tags', [])} ===\n"
            f"Key Findings: {s.get('key_findings', [])}\n"
            f"Full Excerpt:\n{s['content'][:3200].replace(chr(10), ' ')}"
            for s in retrieved_sections
        )
        user_prompt = (
            f"Research Question: {question}\n"
            f"Confidence Threshold: {confidence_threshold:.2f}\n"
            f"Current Revision Cycle: {revision_count}\n\n"
            f"Research Agent Findings JSON:\n{findings.model_dump_json(indent=2)[:4500]}\n\n"
            f"Actual Retrieved PDF Sections ({len(retrieved_sections)}):\n{source_index}\n\n"
            "Audit every claim and return your strict CriticReview JSON."
        )
        review, _ = await run_structured_agent(
            agent_name=self.name,
            run_id=run_id,
            db=self.db,
            llm=self.llm,
            system_prompt=CRITIC_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            output_schema=CriticReview,
            fallback_fn=lambda: _build_fallback_critic(question, findings, retrieved_sections, confidence_threshold),
            provider_override=provider_override,
            inject_malformed_once=inject_malformed_once,
            unrecoverable_malformed=unrecoverable_malformed,
        )

        # Defense-in-depth deterministic citation & conflict verification (multi-process parallel audit)
        audits, det_unsupported, mp_stats = _deterministic_citation_audit(
            findings, retrieved_sections, use_multiprocess=True
        )
        self.db.add_trace(
            run_id,
            event_type="multiprocessing_audit",
            actor=self.name,
            level="info",
            message=(
                f"Parallel claim audit completed via {mp_stats['executor']} "
                f"(workers={mp_stats['workers']}, pids={mp_stats['distinct_pids']}, "
                f"claims={mp_stats['items']}, wall={mp_stats['wall_ms']} ms)"
            ),
            payload=mp_stats,
        )
        if len(findings.claims) == 0:
            review = review.model_copy(
                update={
                    "verdict": "REFUSE_UNSUPPORTED",
                    "confidence_score": min(review.confidence_score, 0.2),
                    "claim_audits": audits,
                }
            )
        elif not findings.has_sufficient_evidence and review.verdict == "PASS":
            review = review.model_copy(
                update={
                    "verdict": "PASS",
                    "confidence_score": min(review.confidence_score, round(confidence_threshold - 0.08, 2)),
                    "missing_evidence_gaps": list(dict.fromkeys(review.missing_evidence_gaps + findings.missing_information)),
                    "claim_audits": audits,
                }
            )
        elif findings.conflicts_observed and review.verdict == "PASS":
            self.db.add_trace(
                run_id,
                event_type="critic_guardrail",
                actor=self.name,
                level="warning",
                message="Critic guardrail caught unresolved contradicting sources and escalated to CONFLICT_ESCALATE.",
            )
            review = review.model_copy(
                update={
                    "verdict": "CONFLICT_ESCALATE",
                    "confidence_score": min(review.confidence_score, 0.58),
                    "contradictions_found": findings.conflicts_observed,
                    "claim_audits": audits,
                }
            )
        elif det_unsupported and review.verdict == "PASS":
            review = review.model_copy(
                update={
                    "verdict": "REVISE",
                    "unsupported_claims": sorted(set(review.unsupported_claims + det_unsupported)),
                    "claim_audits": audits,
                    "revision_instructions": review.revision_instructions
                    + [f"Fix unverifiable citation(s) for claim(s): {', '.join(det_unsupported)}"],
                }
            )
        elif not review.claim_audits:
            review = review.model_copy(update={"claim_audits": audits})

        return review
