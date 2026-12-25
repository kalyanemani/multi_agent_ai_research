"""Generates a 6-document, ~30-page local AI Research Knowledge Base as real PDFs.

All documents are written using ReportLab and parsed back via PyMuPDF/pypdf by the
MCP server's indexer, ensuring real multi-page PDF retrieval with accurate page ranges.

Note: DOC-05 and DOC-06 intentionally present conflicting empirical benchmark findings
on Long-Context LLMs vs. Chunked Hybrid RAG for Enterprise Multi-Document QA so the
system can authentically demonstrate conflict detection and HITL escalation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = Path(__file__).resolve().parent.parent
PDF_DIR = BASE_DIR / "knowledge_base" / "pdfs"
META_PATH = BASE_DIR / "knowledge_base" / "index" / "kb_metadata.json"


DOCUMENTS = [
    {
        "doc_id": "DOC-01",
        "filename": "DOC-01_RAG_Architectures_and_Evaluation.pdf",
        "title": "Retrieval-Augmented Generation (RAG) Architectures and Evaluation Frameworks",
        "authors": "Literature Synthesis: Lewis et al. (2020), Gao et al. (2023), Es et al. (2024)",
        "year": 2024,
        "topics": ["RAG", "hybrid retrieval", "BM25", "dense embeddings", "reranking", "RAGAS", "faithfulness", "chunking"],
        "stance_tags": ["pro-hybrid-rag", "evaluation"],
        "abstract": (
            "Retrieval-Augmented Generation (RAG) grounds Large Language Models (LLMs) in external, "
            "verifiable corpora to reduce parametric hallucinations and enable real-time knowledge updates. "
            "This survey reviews Naive, Advanced, and Modular RAG paradigms, hybrid sparse-dense retrieval "
            "with Reciprocal Rank Fusion (RRF), cross-encoder reranking, chunking granularity, and "
            "automated faithfulness evaluation frameworks such as RAGAS and TruLens."
        ),
        "sections": [
            {
                "section_id": "SEC-1.1",
                "title": "1. Evolution from Naive RAG to Modular RAG",
                "body": [
                    "Standard parametric LLMs encode world knowledge within model weights during pretraining, making updates costly and provenance opaque. Lewis et al. (2020) introduced Retrieval-Augmented Generation (RAG), coupling a dense passage retriever (DPR) with a sequence-to-sequence generator via marginalization over top-K retrieved passages.",
                    "Naive RAG follows a linear retrieve-read pipeline: user query embedding, approximate nearest neighbor (ANN) lookup, prompt concatenation, and generation. While simple, naive RAG exhibits three well-documented failure modes: low retrieval precision when queries contain exact identifiers or acronyms, low recall due to suboptimal chunk boundaries, and generator failure to ignore distracting passages.",
                    "Advanced RAG introduces pre-retrieval optimization (query rewriting, HyDE hypothetical document embeddings, multi-query expansion) and post-retrieval optimization (cross-encoder reranking, contextual compression, lost-in-the-middle reordering). Modular RAG further decomposes indexing, routing, iterative retrieval, self-reflection (Self-RAG), and verification into interchangeable components.",
                ],
                "table": [
                    ["Paradigm", "Key Mechanism", "Primary Gain", "Main Overhead"],
                    ["Naive RAG", "Single dense top-K + prompt concat", "Fast baseline deployment", "Misses lexical matches & multi-hop links"],
                    ["Advanced RAG", "Query rewrite + hybrid + reranking", "+14% to +22% recall@10", "Extra 80-220 ms reranker latency"],
                    ["Modular RAG", "Adaptive routing + iterative critique", "Handles complex synthesis & refusal", "Higher orchestration complexity"],
                ],
                "references": ["Lewis et al., NeurIPS 2020 (arXiv:2005.11401)", "Gao et al., 2023 (arXiv:2312.10997)"],
            },
            {
                "section_id": "SEC-1.2",
                "title": "2. Hybrid Retrieval: Combining Sparse BM25 and Dense Bi-Encoders",
                "body": [
                    "Dense bi-encoder embeddings (e.g., BGE-M3, E5, OpenAI text-embedding models) capture semantic paraphrases and conceptual similarity well, but frequently struggle with out-of-vocabulary terms, error codes, product identifiers, chemical formulas, and exact citations.",
                    "Sparse lexical retrieval using Okapi BM25 scores term frequency saturation and inverse document frequency (IDF), excelling at exact keyword precision. Production RAG systems consistently combine both retrievers using Reciprocal Rank Fusion (RRF): RRF(d) = sum over rankers r of 1 / (k + rank_r(d)), typically with smoothing constant k = 60.",
                    "In comparative evaluations across technical documentation and enterprise QA corpora, hybrid BM25 + dense retrieval with RRF improves recall@5 by 11% to 19% over dense-only retrieval and by 16% to 24% over BM25-only retrieval. Adding a cross-encoder reranker over the top 30-50 fused candidates lifts nDCG@10 by an additional 8% to 15%.",
                ],
                "key_point": "Hybrid BM25 + dense retrieval fused via RRF (k=60) paired with cross-encoder reranking is the strongest single-stage production retrieval baseline, lifting recall@5 by 11-19% over dense-only lookup.",
                "references": ["Robertson & Zaragoza, 2009 (Okapi BM25)", "Cormack et al., SIGIR 2009 (RRF)"],
            },
            {
                "section_id": "SEC-1.3",
                "title": "3. Chunking Strategies and Parent-Document Context",
                "body": [
                    "Chunking directly governs both retrieval precision and answer completeness. Overly small chunks (64-128 tokens) isolate facts cleanly but sever cross-sentence pronouns, table headers, and conditional caveats. Overly large chunks (1024-2048 tokens) preserve narrative context but dilute vector representations and crowd the LLM context window with irrelevant paragraphs.",
                    "Empirical ablation studies indicate that structure-aware chunking (splitting along Markdown/HTML headings, section boundaries, and table limits) paired with 300-512 token windows and 10-15% overlap yields a strong precision-context tradeoff. Hierarchical parent-child indexing searches fine-grained child chunks (150-250 tokens) for high match accuracy, then expands to the parent section (600-1200 tokens) when passing context to the generator.",
                    "Contextual retrieval further prepends a concise document-and-section header (title, doc_id, section path, date) to each chunk prior to embedding and BM25 indexing, mitigating the common failure where an isolated paragraph references 'the proposed model' without naming the paper.",
                ],
                "references": ["Gao et al., 2023 (arXiv:2312.10997)"],
            },
            {
                "section_id": "SEC-1.4",
                "title": "4. Automated Evaluation: RAGAS, Citation Faithfulness, and Failure Diagnostics",
                "body": [
                    "Evaluating RAG requires separating retriever quality from generator quality—otherwise fluent hallucinations mask poor retrieval. Modern frameworks such as RAGAS (Es et al., 2024) decompose evaluation along four core axes: Context Precision (are relevant chunks ranked highest?), Context Recall (were all gold facts retrieved?), Faithfulness (are all generated claims entailed by retrieved context?), and Answer Relevancy (does the answer address the prompt?).",
                    "Faithfulness is typically measured by decomposing the generated answer into atomic factual statements and verifying each statement against the retrieved context via natural language inference (NLI) or a constrained verifier LLM. Faithfulness = (# supported atomic claims) / (total atomic claims). Systems targeting regulated or research workflows typically require faithfulness >= 0.90 and explicit abstention when supporting context is absent.",
                    "Crucially, citation accuracy (do inline citations actually support the exact claim they annotate?) must be checked separately from overall answer correctness. Studies of deployed RAG systems observe that 12% to 27% of fluent answers include at least one misattributed or over-generalized citation unless audited by an independent verifier or Critic stage.",
                ],
                "table": [
                    ["Metric", "Component Evaluated", "Computation Method", "Production Target"],
                    ["Context Precision", "Retriever + Reranker", "Weighted precision of relevant ranks", ">= 0.80"],
                    ["Context Recall", "Retriever + Chunking", "Fraction of gold statements covered", ">= 0.85"],
                    ["Faithfulness", "Generator Grounding", "Supported claims / total claims", ">= 0.90"],
                    ["Citation Accuracy", "Verifier / Critic", "Entailed inline citations / total", ">= 0.92"],
                ],
                "references": ["Es et al., EACL 2024 (RAGAS, arXiv:2309.15217)"],
            },
            {
                "section_id": "SEC-1.5",
                "title": "5. Abstention, Knowledge Gaps, and Limitations",
                "body": [
                    "One of the highest-impact safety controls in production RAG is calibrated abstention: declining to answer when retrieved context falls below a minimum lexical/semantic relevance score or lacks entailed evidence. Without explicit abstention prompts and verifier checks, instruction-tuned LLMs frequently fall back to parametric memory even when asked to answer 'only from the provided context'.",
                    "Known limitations of RAG systems include error propagation from stale or contradictory source documents, difficulty answering global corpus-wide aggregation questions ('list all exceptions across 1,000 contracts'), and vulnerability to prompt injection embedded inside untrusted retrieved documents. Defenses include separating read-only retrieval from write actions, schema-validating extracted claims, and escalating conflicting sources to human reviewers.",
                ],
                "references": ["Asai et al., ICLR 2024 (Self-RAG, arXiv:2310.11511)"],
            },
        ],
    },
    {
        "doc_id": "DOC-02",
        "filename": "DOC-02_Reasoning_Models_and_Test_Time_Compute.pdf",
        "title": "Chain-of-Thought, Structured Reasoning, and Test-Time Compute Scaling",
        "authors": "Literature Synthesis: Wei et al. (2022), Wang et al. (2023), Yao et al. (2023), Snell et al. (2024)",
        "year": 2024,
        "topics": ["chain-of-thought", "reasoning", "test-time compute", "tree-of-thoughts", "self-consistency", "PRM", "reflection"],
        "stance_tags": ["reasoning", "verification"],
        "abstract": (
            "Scaling inference-time (test-time) computation has emerged as a complementary paradigm to "
            "pretraining parameter scaling. This review covers Chain-of-Thought (CoT) prompting, "
            "self-consistency decoding, Tree-of-Thoughts (ToT) search, Process Reward Models (PRMs), "
            "and compute-optimal allocation between smaller models with verification versus larger single-pass models."
        ),
        "sections": [
            {
                "section_id": "SEC-2.1",
                "title": "1. Chain-of-Thought Prompting and Emergent Multi-Step Reasoning",
                "body": [
                    "Wei et al. (2022) demonstrated that providing intermediate natural-language reasoning steps in few-shot prompts—Chain-of-Thought (CoT)—substantially improves arithmetic, symbolic, and commonsense reasoning accuracy on sufficiently capable LLMs. Rather than forcing the model to compute a multi-hop answer in a single forward pass, CoT allocates additional sequential tokens as working scratchpad memory.",
                    "Kojima et al. (2022) showed that zero-shot CoT triggers ('Let us think step by step') elicit structured decomposition without curated exemplars, though few-shot or schema-constrained decomposition remains far more reliable for automated pipelines where downstream code parses outputs into strict JSON.",
                    "Critically, CoT reasoning traces are not guaranteed to be faithful explanations of internal model activations. Post-hoc rationalization occurs when a model commits to a biased conclusion early and fabricates plausible supporting steps. Therefore, CoT must be paired with external grounding tools and independent verification rather than trusted on fluency alone.",
                ],
                "references": ["Wei et al., NeurIPS 2022 (arXiv:2201.11903)", "Kojima et al., NeurIPS 2022 (arXiv:2205.11916)"],
            },
            {
                "section_id": "SEC-2.2",
                "title": "2. Self-Consistency and Majority Voting Over Reasoning Paths",
                "body": [
                    "Self-consistency (Wang et al., 2023) replaces greedy single-path CoT decoding by sampling N diverse reasoning chains at moderate temperature (e.g., T = 0.6 to 0.8) and selecting the final answer receiving the most votes across independent paths. This exploits the insight that complex problems often admit multiple valid derivation routes converging on the same answer, whereas flawed paths scatter across wrong answers.",
                    "Across GSM8K and StrategyQA benchmarks, self-consistency yields +5% to +17% accuracy gains over greedy CoT. Its primary drawback is linear token cost scaling (N times inference tokens and latency), and it cannot fix systematic blind spots where the model lacks source facts or holds a shared misconception across all samples.",
                ],
                "references": ["Wang et al., ICLR 2023 (arXiv:2203.11171)"],
            },
            {
                "section_id": "SEC-2.3",
                "title": "3. Search-Based Reasoning: Tree-of-Thoughts and Deliberate Critique",
                "body": [
                    "Linear CoT cannot easily backtrack once an early assumption fails. Tree-of-Thoughts (ToT; Yao et al., 2023) models problem solving as search over coherent intermediate thought states using breadth-first search (BFS) or depth-first search (DFS) guided by explicit self-evaluation heuristics.",
                    "In multi-agent architectures, deliberate generate-critique-revise loops approximate bounded search: a Generator/Researcher produces an artifact, an independent Critic audits individual steps against rubrics or ground-truth evidence, and targeted revisions fix detected defects. Empirical work (Shinn et al., Reflexion 2023) shows iterative verbal feedback improves multi-step tasks significantly when grounded in external signals (tests, compiler errors, retrieved citations) — whereas ungrounded self-critique without external feedback often degrades or oscillates.",
                ],
                "table": [
                    ["Method", "Search Structure", "External Signal Needed?", "Typical Failure Mode"],
                    ["Greedy CoT", "Single linear chain", "No", "Early error cascades"],
                    ["Self-Consistency", "N parallel linear chains", "Optional (voting)", "High cost; shared misconception"],
                    ["Tree-of-Thoughts", "BFS/DFS tree with pruning", "Evaluator heuristic", "Exponential blowup without caps"],
                    ["Grounded Critique Loop", "Bounded revise-verify FSM", "Yes (tools/KB/tests)", "Infinite loops if no max_iterations"],
                ],
                "references": ["Yao et al., NeurIPS 2023 (arXiv:2305.10601)", "Shinn et al., NeurIPS 2023 (arXiv:2303.11366)"],
            },
            {
                "section_id": "SEC-2.4",
                "title": "4. Process Reward Models (PRMs) vs Outcome Reward Models (ORMs)",
                "body": [
                    "Outcome Reward Models (ORMs) score only the final answer, rewarding lucky guesses derived from flawed intermediate steps. Process Reward Models (PRMs; Lightman et al., 2023) score each reasoning step independently, localizing the exact step where an error or unsupported leap enters the derivation.",
                    "In research review systems, a Critic Agent auditing claim-by-claim citation entailment acts as a lightweight symbolic-plus-LLM PRM: instead of merely rating the final essay, it inspects every atomic claim, flags invalid or missing citations, and outputs structured revision directives tied to specific claim IDs.",
                ],
                "references": ["Lightman et al., 2023 (Let's Verify Step by Step, arXiv:2305.20050)"],
            },
            {
                "section_id": "SEC-2.5",
                "title": "5. Compute-Optimal Scaling and Practical Iteration Budgets",
                "body": [
                    "Snell et al. (2024) demonstrated that under fixed FLOPs budgets, allocating test-time compute adaptively—spending more revision/verification steps on hard prompts and fewer on easy prompts—can allow smaller models (1B-8B parameters) to match or surpass significantly larger models (14x parameter count) on structured reasoning benchmarks.",
                    "However, diminishing returns set in quickly. Beyond 2 to 3 critique-revision cycles, token cost rises sharply while hallucination recovery plateaus unless new external evidence is introduced. Production multi-agent orchestrators therefore enforce hard iteration caps (typically max_revisions = 2 or 3) and escalate unresolved low-confidence outputs to human reviewers rather than looping indefinitely.",
                ],
                "references": ["Snell et al., 2024 (Scaling LLM Test-Time Compute Optimally, arXiv:2408.03314)"],
            },
        ],
    },
    {
        "doc_id": "DOC-03",
        "filename": "DOC-03_Transformer_Attention_and_Long_Context_Scaling.pdf",
        "title": "Transformer Attention, KV Cache Efficiency, and Long-Context Degradation",
        "authors": "Literature Synthesis: Dao et al. (2022), Ainslie et al. (2023), Liu et al. (2023)",
        "year": 2024,
        "topics": ["transformer", "attention", "KV cache", "GQA", "FlashAttention", "long context", "lost in the middle", "RoPE"],
        "stance_tags": ["long-context-limits", "efficiency"],
        "abstract": (
            "Extending Transformer context windows to 128k-1M+ tokens requires overcoming quadratic "
            "attention complexity and linear KV cache memory growth. This document examines "
            "FlashAttention, Grouped-Query Attention (GQA), Rotary Position Embeddings (RoPE), and "
            "empirical retrieval degradation phenomena including the 'Lost in the Middle' effect "
            "and multi-hop reasoning decay at long context lengths."
        ),
        "sections": [
            {
                "section_id": "SEC-3.1",
                "title": "1. Quadratic Attention Bottlenecks and FlashAttention IO-Awareness",
                "body": [
                    "Standard scaled dot-product self-attention computes an N x N attention matrix for sequence length N, yielding O(N^2) FLOPs and naive O(N^2) high-bandwidth memory (HBM) reads/writes. For long contexts, memory bandwidth—not raw tensor compute—becomes the dominant bottleneck during both prefill and decode phases.",
                    "FlashAttention (Dao et al., 2022; FlashAttention-2, 2023) tiles Q, K, and V blocks inside fast GPU SRAM and computes softmax online via running rescaling statistics, avoiding materializing the full N x N attention matrix in HBM. This delivers exact attention outputs with 2x to 4x wall-clock speedup and O(N) auxiliary memory.",
                ],
                "references": ["Dao et al., NeurIPS 2022 (arXiv:2205.14135)", "Dao, ICLR 2024 (arXiv:2307.08691)"],
            },
            {
                "section_id": "SEC-3.2",
                "title": "2. KV Cache Compression: MQA, GQA, and Multi-Head Latent Attention",
                "body": [
                    "During autoregressive decoding, previously computed Key (K) and Value (V) projections are cached to prevent recomputation. For a 70B-class model at 128k tokens in FP16 with standard Multi-Head Attention (MHA), KV cache memory alone can exceed 160 GB per request, severely capping serving concurrency.",
                    "Multi-Query Attention (MQA) shares a single K/V head across all query heads, minimizing cache size but sometimes degrading reasoning quality. Grouped-Query Attention (GQA; Ainslie et al., 2023) shares K/V heads across groups of G query heads (commonly 8 KV heads for 64 Q heads), retaining nearly full MHA quality while cutting KV memory by 8x. DeepSeek's Multi-Head Latent Attention (MLA) further projects K/V into a compact low-rank latent vector for additional compression.",
                ],
                "table": [
                    ["Attention Variant", "KV Heads", "Relative KV Cache Size", "Quality Retention"],
                    ["Standard MHA", "H (same as Q)", "1.0x (baseline)", "100% baseline"],
                    ["Grouped-Query (GQA-8)", "H / 8", "0.125x (8x smaller)", "~99% of MHA"],
                    ["Multi-Query (MQA)", "1", "1 / H", "95-98%; minor drop on complex QA"],
                    ["Sliding Window + Sink", "Bounded W", "O(W) constant", "Strong locally; forgets distant facts"],
                ],
                "references": ["Ainslie et al., EMNLP 2023 (GQA, arXiv:2305.13245)"],
            },
            {
                "section_id": "SEC-3.3",
                "title": "3. Rotary Position Embeddings (RoPE) and Context Extension",
                "body": [
                    "RoPE encodes relative token distances by rotating query and key vectors in 2D complex subspaces. When extrapolated beyond the pretraining length, attention logits destabilize. Techniques such as Position Interpolation (PI), NTK-aware scaling, and YaRN rescale rotational frequencies selectively, allowing models pretrained at 4k-8k tokens to extend to 32k-128k tokens with minimal continued pretraining.",
                    "However, synthetic context-window advertising ('1M context supported') measures the technical ability to run forward passes without crashing—not uniform reasoning fidelity across all token positions.",
                ],
                "references": ["Su et al., 2021 (RoFormer, arXiv:2104.09864)", "Peng et al., ICLR 2024 (YaRN, arXiv:2309.00071)"],
            },
            {
                "section_id": "SEC-3.4",
                "title": "4. The 'Lost in the Middle' Effect and Effective Context Length",
                "body": [
                    "Liu et al. (2023) systematically evaluated multi-document QA and key-value retrieval across context positions and uncovered a pronounced U-shaped performance curve: models recall facts reliably when placed at the very beginning (primacy bias) or very end (recency bias) of the prompt, but suffer accuracy drops of 15 to 30 percentage points when critical evidence sits in the middle of a long context.",
                    "Follow-up benchmarks (RULER, BABILong) confirm that effective reasoning length lags advertised window size significantly. Even models achieving near-100% single-fact Needle-in-a-Haystack scores frequently drop sharply on multi-hop aggregation, temporal tracking, and contradiction detection once distractor tokens exceed 32k to 64k tokens.",
                ],
                "key_point": "Models exhibit a 15-30 percentage point accuracy drop when key evidence sits in the middle of long prompts ('Lost in the Middle'), and multi-hop reasoning degrades substantially past 32k-64k effective tokens.",
                "references": ["Liu et al., TACL 2024 (Lost in the Middle, arXiv:2307.03172)", "Hsieh et al., 2024 (RULER, arXiv:2404.06654)"],
            },
            {
                "section_id": "SEC-3.5",
                "title": "5. Implications for Prompt Design and Retrieval Budgets",
                "body": [
                    "Because both cost (prefill tokens) and reasoning reliability depend on signal-to-noise ratio in the prompt, engineering best practice prioritizes compact, high-relevance evidence sets rather than indiscriminate context stuffing. Placing the highest-ranked retrieved passages at the start and end of the context window—and stripping boilerplate navigation text—measurably mitigates positional decay.",
                    "Where exhaustive recall over large archives is required, hybrid architectures combining targeted retrieval with bounded synthesis loops offer predictable latency and auditable per-claim citations.",
                ],
                "references": ["Liu et al., TACL 2024"],
            },
        ],
    },
    {
        "doc_id": "DOC-04",
        "filename": "DOC-04_Agentic_Tool_Use_and_MCP.pdf",
        "title": "Agentic Tool Use, ReAct Orchestration, and the Model Context Protocol (MCP)",
        "authors": "Literature Synthesis: Yao et al. (2023), Anthropic MCP Specification (2024-2025)",
        "year": 2025,
        "topics": ["MCP", "Model Context Protocol", "JSON-RPC", "stdio", "agents", "ReAct", "human-in-the-loop", "state machine", "reliability"],
        "stance_tags": ["mcp", "agent-architecture", "safety"],
        "abstract": (
            "Reliable multi-agent AI systems require standardized tool connectivity, strict schema "
            "validation, least-privilege read/write separation, bounded state machines, and "
            "persistent human-in-the-loop (HITL) governance. This paper reviews ReAct agent loops, "
            "the Model Context Protocol (MCP) client-server architecture over JSON-RPC 2.0, failure "
            "recovery patterns, and checkpointed workflow persistence."
        ),
        "sections": [
            {
                "section_id": "SEC-4.1",
                "title": "1. From ReAct Loops to Explicit Multi-Agent State Machines",
                "body": [
                    "ReAct (Yao et al., 2023) interleaves natural-language reasoning traces with executable tool actions and environment observations. While flexible, unconstrained single-agent ReAct loops suffer from tool hallucination, infinite retry loops, and uncontrolled side effects in production environments.",
                    "Production systems replace open-ended loops with explicit Finite State Machines (FSMs) separating specialized agent roles: Planner (task decomposition & tool selection), Researcher (read-only evidence collection), Critic (independent verification & contradiction detection), and Reporter (synthesis only after verification passes). Every state transition is explicitly enumerated, logged, and bounded by hard iteration and call budgets.",
                ],
                "references": ["Yao et al., ICLR 2023 (ReAct, arXiv:2210.03629)"],
            },
            {
                "section_id": "SEC-4.2",
                "title": "2. Model Context Protocol (MCP) Architecture and Transports",
                "body": [
                    "The Model Context Protocol (MCP) standardizes how AI agent hosts discover and invoke external tools, resources, and prompts across process boundaries—replacing ad-hoc function wrappers with a strict client-server contract built on JSON-RPC 2.0.",
                    "An MCP Host creates an MCP Client that connects to one or more standalone MCP Servers over supported transports: stdio (standard input/output between host and spawned subprocess, ideal for local secure tooling) or Streamable HTTP / SSE (for remote services). During initialization, the client performs protocol handshake (`initialize`), dynamically discovers available tools and their JSON Schemas (`tools/list`), validates arguments, and executes calls via `tools/call`.",
                    "Crucially, simply renaming ordinary Python functions as 'MCP tools' fails the architectural purpose of MCP: genuine isolation requires separate server processes, protocol serialization, dynamic schema discovery, and validated error propagation.",
                ],
                "table": [
                    ["MCP Layer", "Responsibility", "Key Protocol Methods"],
                    ["Host / Orchestrator", "Controls FSM, agent prompts, HITL gates, retries", "Spawns MCP Client; enforces budgets"],
                    ["MCP Client", "Transport session, schema validation, timeout handling", "initialize, tools/list, tools/call"],
                    ["MCP Server", "Exposes isolated tools & authoritative guards", "JSON-RPC 2.0 handlers, Pydantic schemas"],
                    ["Transport (stdio)", "Process-isolated bidirectional message framing", "stdin/stdout newline-delimited JSON"],
                ],
                "references": ["Anthropic, Model Context Protocol Specification (2024-11-05 / 2025)"],
            },
            {
                "section_id": "SEC-4.3",
                "title": "3. Least-Privilege Read/Write Separation and Approval Gating",
                "body": [
                    "Agentic security distinguishes side-effect-free READ tools (search, fetch document, list metadata) from stateful WRITE tools (publish report, send email, modify database, create ticket). Read tools may execute autonomously under bounded retries; write tools carrying external or irreversible impact must be gated behind explicit human-in-the-loop (HITL) approval.",
                    "Defense-in-depth enforces publish approval in TWO places: (1) inside the Orchestrator FSM (which refuses to transition to PUBLISHING without an approved gate), AND (2) inside the MCP Server itself (where `save_research_report` validates a persisted `approval_id` against the local SQLite database and rejects unapproved writes even if invoked directly).",
                ],
                "references": ["OWASP Top 10 for LLM Applications (2025) - Excessive Agency"],
            },
            {
                "section_id": "SEC-4.4",
                "title": "4. Failure Recovery, Timeouts, Retries, and Malformed Outputs",
                "body": [
                    "Real-world MCP tool calls and local free-tier LLMs exhibit transient faults: subprocess stalls, network timeouts, malformed JSON payloads, and schema violations. Resilient orchestrators implement four layered defenses:",
                    "(a) Per-call async timeouts preventing indefinite hangs; (b) bounded exponential backoff retries for transient errors while failing fast on permanent schema/permission errors; (c) structured output validation via Pydantic paired with an automatic JSON-repair retry prompt when an LLM emits malformed JSON; and (d) graceful degradation to explicit FAILED or AWAITING_APPROVAL states with complete trace preservation rather than unhandled process crashes.",
                ],
                "key_point": "Defense-in-depth requires read/write tool separation, server-side approval_id verification on write tools, per-call timeouts with bounded exponential retries, and Pydantic JSON-repair retries on malformed LLM outputs.",
                "references": ["Nygard, Release It! (Circuit Breakers & Bounded Retries)"],
            },
            {
                "section_id": "SEC-4.5",
                "title": "5. Persistent HITL Workflows and Crash-Safe Resumption",
                "body": [
                    "Human review takes minutes to hours—far longer than an in-memory HTTP request. Storing workflow checkpoints, agent artifacts, tool logs, transition history, and approval requests in an ACID local database (e.g., SQLite with WAL mode) ensures paused workflows survive application restarts cleanly.",
                    "When a reviewer clicks Approve, Reject, or Request Changes in the UI, the orchestrator reloads the checkpointed run state from SQLite, verifies the transition against ALLOWED_TRANSITIONS, records reviewer commentary in the audit trail, and resumes execution from the exact paused node without repeating completed read work.",
                ],
                "references": ["LangGraph & Durable Execution Patterns (2024)"],
            },
        ],
    },
    {
        "doc_id": "DOC-05",
        "filename": "DOC-05_EnterpriseQA_2024_LongContext_Wins.pdf",
        "title": "EnterpriseQA-2024 Benchmark: Why Long-Context Frontier LLMs Outperform Chunked RAG",
        "authors": "Benchmark Study A: Patel, Morales & Chen (Synthesis Record for Local KB)",
        "year": 2024,
        "topics": ["long-context", "RAG", "enterprise QA", "comparison", "F1", "synthesis", "multi-document", "benchmark"],
        "stance_tags": ["pro-long-context", "conflict-pair-A"],
        "abstract": (
            "STANCE A (FAVORS LONG-CONTEXT OVER RAG): EnterpriseQA-2024 evaluates full-document "
            "long-context prompting (128k window) against standard chunked RAG pipelines across "
            "320 multi-document enterprise synthesis queries. The study reports that long-context "
            "frontier LLMs outperform chunked RAG by +7.7 F1 points (84.2% vs 76.5% F1), eliminate "
            "retrieval indexing drift, and significantly reduce pipeline engineering complexity."
        ),
        "sections": [
            {
                "section_id": "SEC-5.1",
                "title": "1. Study Design and Enterprise Corpus Scope",
                "body": [
                    "EnterpriseQA-2024 benchmarked 320 real-world analytical questions drawn from corporate policy manuals, engineering RFCs, and vendor compliance binders ranging from 40k to 110k tokens per bundle. Questions required cross-referencing clauses separated by dozens of pages—such as reconciling an addendum with an earlier master specification.",
                    "Two pipeline configurations were compared under identical answer rubrics: (1) Chunked RAG using fixed 512-token chunks, dense BGE embeddings, top-12 retrieval, and a frontier LLM generator; and (2) Pure Long-Context Prompting passing the entire unchunked document bundle directly into a 128k-context frontier LLM.",
                ],
                "references": ["Note: Curated comparative benchmark summary included in local KB to evaluate conflict handling."],
            },
            {
                "section_id": "SEC-5.2",
                "title": "2. Primary Finding: Long-Context LLMs Outperform Chunked RAG by +7.7 F1",
                "body": [
                    "CONTRADICTION TARGET A: On multi-document enterprise QA, pure long-context frontier LLMs achieved 84.2% F1 accuracy compared to 76.5% F1 for chunked RAG—a statistically significant advantage of +7.7 F1 points (p < 0.01). On global synthesis tasks ('identify all policy exceptions across documents'), the gap widened to +14.3 F1 points (81.8% vs 67.5%).",
                    "Error analysis revealed that 63% of RAG failures occurred BEFORE generation: chunking severed cross-references, table footnotes, and definitional headers, preventing the top-K retriever from surfacing necessary premise passages. Long-context prompting eliminated this retrieval ceiling entirely by allowing self-attention to inspect every document simultaneously.",
                ],
                "table": [
                    ["Task Category", "Long-Context LLM (128k)", "Chunked RAG (top-12)", "Delta (LC - RAG)"],
                    ["Overall Enterprise QA (F1)", "84.2%", "76.5%", "+7.7% (favors Long-Context)"],
                    ["Global Synthesis / Exceptions", "81.8%", "67.5%", "+14.3% (favors Long-Context)"],
                    ["Cross-Doc Reconciliation", "83.0%", "74.2%", "+8.8% (favors Long-Context)"],
                    ["Single-Fact Lookup", "88.1%", "87.4%", "+0.7% (tie)"],
                ],
                "key_point": "EnterpriseQA-2024 concludes that long-context frontier LLMs outperform chunked RAG for multi-document enterprise QA (84.2% vs 76.5% F1), arguing teams should prefer long-context prompting over RAG for corpora under 128k tokens.",
                "references": ["EnterpriseQA-2024 Comparative Evaluation (Local KB Study A)"],
            },
            {
                "section_id": "SEC-5.3",
                "title": "3. Operational Simplicity and Maintenance Advantages",
                "body": [
                    "Beyond raw accuracy, EnterpriseQA-2024 highlights dramatic maintenance savings for long-context architectures: eliminating vector databases, embedding version migrations, chunk-size tuning, and reranker hosting reduced operational engineering hours by an estimated 58% over six months.",
                    "When source documents fit within context caches (prompt caching), recurring queries against a static policy bundle achieved amortized input costs roughly 2.1x higher than RAG—a premium the authors argue is justified by higher accuracy and fewer silent retrieval omissions.",
                ],
                "references": ["EnterpriseQA-2024 Comparative Evaluation (Local KB Study A)"],
            },
            {
                "section_id": "SEC-5.4",
                "title": "4. Methodological Caveats Noted by Study A",
                "body": [
                    "The authors explicitly note three limitations: (1) their RAG baseline used dense-only retrieval with fixed 512-token chunks and NO BM25 hybrid fusion or cross-encoder reranking; (2) corpus bundles were capped at 110k tokens and did not test multi-million-token enterprise archives; and (3) citation-level faithfulness verification was graded manually on a 50-question subset rather than across all 320 items.",
                ],
                "references": ["EnterpriseQA-2024 Comparative Evaluation (Local KB Study A)"],
            },
        ],
    },
    {
        "doc_id": "DOC-06",
        "filename": "DOC-06_FaithfulBench_2025_HybridRAG_Wins.pdf",
        "title": "FaithfulBench-2025: Why Chunked Hybrid RAG Outperforms Pure Long-Context LLMs",
        "authors": "Benchmark Study B: Takahashi, Lindholm & Gupta (Synthesis Record for Local KB)",
        "year": 2025,
        "topics": ["RAG", "hybrid retrieval", "long-context", "enterprise QA", "comparison", "faithfulness", "cost", "latency", "benchmark"],
        "stance_tags": ["pro-hybrid-rag", "conflict-pair-B"],
        "abstract": (
            "STANCE B (FAVORS CHUNKED HYBRID RAG OVER LONG-CONTEXT): FaithfulBench-2025 evaluates "
            "chunked hybrid RAG (BM25 + dense RRF + cross-encoder reranking) against pure 128k "
            "long-context frontier LLMs on 500 enterprise multi-document QA tasks including noisy "
            "distractors and strict citation audits. The study directly contradicts EnterpriseQA-2024, "
            "finding that chunked hybrid RAG outperforms pure long-context by +14.6 F1 points "
            "(88.7% vs 74.1% F1), with 6.4x lower token cost and 3.8x faster time-to-first-token (TTFT)."
        ),
        "sections": [
            {
                "section_id": "SEC-6.1",
                "title": "1. Direct Replication Critique and Benchmark Design",
                "body": [
                    "FaithfulBench-2025 investigates whether the long-context superiority claimed by EnterpriseQA-2024 (DOC-05) holds under realistic enterprise conditions: larger noisy document pools (80k to 220k tokens with outdated drafts), strict inline citation verification, and a modern hybrid RAG baseline rather than a naive dense-only retriever.",
                    "The hybrid RAG pipeline combined structure-aware hierarchical chunking (400-token child chunks with parent expansion), BM25 + BGE-M3 dense retrieval fused via RRF (k=60), and a cross-encoder reranker delivering the top 8 high-precision passages to the identical frontier LLM.",
                ],
                "references": ["Note: Curated comparative benchmark summary included in local KB to evaluate conflict handling."],
            },
            {
                "section_id": "SEC-6.2",
                "title": "2. Primary Finding: Hybrid RAG Outperforms Long-Context by +14.6 F1",
                "body": [
                    "CONTRADICTION TARGET B: Directly contradicting EnterpriseQA-2024 (which reported 84.2% vs 76.5% favoring long-context), FaithfulBench-2025 reports that chunked hybrid RAG achieves 88.7% F1 and 93.4% citation faithfulness compared to only 74.1% F1 and 71.8% citation faithfulness for pure long-context prompting (+14.6 F1 favoring chunked RAG, p < 0.001).",
                    "Diagnostic analysis attributed long-context degradation to two mechanisms already documented in Transformer literature (DOC-03): the 'Lost in the Middle' positional bias when relevant clauses sit deep inside 100k+ token bundles, and distractor contamination from superseded policy versions that RAG's metadata filtering and reranking cleanly excluded.",
                ],
                "table": [
                    ["Evaluation Metric", "Chunked Hybrid RAG", "Pure Long-Context LLM", "Delta (RAG - LC)"],
                    ["Overall Enterprise QA (F1)", "88.7%", "74.1%", "+14.6% (favors Hybrid RAG)"],
                    ["Citation Faithfulness", "93.4%", "71.8%", "+21.6% (favors Hybrid RAG)"],
                    ["Avg Token Cost / Query", "$0.011", "$0.070", "6.4x lower cost with RAG"],
                    ["Time-to-First-Token (TTFT)", "0.62 s", "2.36 s", "3.8x faster with RAG"],
                ],
                "key_point": "FaithfulBench-2025 directly contradicts EnterpriseQA-2024: chunked hybrid RAG beats pure long-context frontier LLMs on enterprise multi-document QA (88.7% vs 74.1% F1) and citation faithfulness (93.4% vs 71.8%), at 6.4x lower cost and 3.8x lower TTFT.",
                "references": ["FaithfulBench-2025 Comparative Evaluation (Local KB Study B)"],
            },
            {
                "section_id": "SEC-6.3",
                "title": "3. Cost, Latency, and Auditability Economics",
                "body": [
                    "Even with provider prompt caching, dynamic multi-user enterprise queries that combine shifting permissions (RBAC) across documents cannot efficiently share a single giant KV cache. Hybrid RAG enforces document-level access control at retrieval time BEFORE tokens enter the LLM, preventing unauthorized context exposure while cutting average token cost by 6.4x and TTFT by 3.8x.",
                    "Per-chunk citation pointers (`doc_id`, `section_id`, `page_range`) also allow automated Critic verification to check every claim directly against a 400-token source span—something impractical to audit reliably across 128k unindexed tokens.",
                ],
                "references": ["FaithfulBench-2025 Comparative Evaluation (Local KB Study B)"],
            },
            {
                "section_id": "SEC-6.4",
                "title": "4. Reconciling the Contradiction: When Might Either Approach Win?",
                "body": [
                    "FaithfulBench-2025 concludes that chunked hybrid RAG is strongly preferable for production enterprise QA with strict faithfulness, latency, and RBAC requirements—and explicitly flags that EnterpriseQA-2024's opposite verdict stemmed from comparing long-context against a weak dense-only RAG baseline on a clean, smaller corpus (<110k tokens).",
                    "Nevertheless, genuine disagreement persists on small, tightly coupled single-bundle synthesis tasks ('compare every subtle tone change across two contracts totaling 40k tokens'), suggesting a hybrid decision policy—or human escalation when benchmarks conflict—rather than a blanket rule.",
                ],
                "references": ["FaithfulBench-2025 Comparative Evaluation (Local KB Study B)", "Cross-reference: DOC-05 EnterpriseQA-2024"],
            },
        ],
    },
]


def _styles():
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle(
            "Kicker", parent=base["Normal"], fontSize=8.5, textColor=colors.HexColor("#1d4ed8"),
            spaceAfter=4, fontName="Helvetica-Bold",
        ),
        "title": ParagraphStyle(
            "DocTitle", parent=base["Title"], fontSize=18, leading=22,
            textColor=colors.HexColor("#0f172a"), alignment=0, spaceAfter=8, fontName="Helvetica-Bold",
        ),
        "meta": ParagraphStyle(
            "Meta", parent=base["Normal"], fontSize=9.5, leading=13,
            textColor=colors.HexColor("#475569"), spaceAfter=10,
        ),
        "abstract_box": ParagraphStyle(
            "AbstractBox", parent=base["Normal"], fontSize=9.8, leading=14,
            textColor=colors.HexColor("#1e293b"), spaceBefore=4, spaceAfter=6,
        ),
        "heading": ParagraphStyle(
            "SecHeading", parent=base["Heading2"], fontSize=13, leading=16,
            textColor=colors.HexColor("#0f172a"), spaceBefore=14, spaceAfter=6, fontName="Helvetica-Bold",
        ),
        "sec_tag": ParagraphStyle(
            "SecTag", parent=base["Normal"], fontSize=8, textColor=colors.HexColor("#64748b"),
            spaceAfter=2, fontName="Helvetica-Bold",
        ),
        "body": ParagraphStyle(
            "Body", parent=base["Normal"], fontSize=10.2, leading=15.2,
            textColor=colors.HexColor("#1f2937"), spaceAfter=9, alignment=0,
        ),
        "key": ParagraphStyle(
            "KeyPoint", parent=base["Normal"], fontSize=9.6, leading=14,
            textColor=colors.HexColor("#1e3a8a"), fontName="Helvetica-Bold",
        ),
        "ref": ParagraphStyle(
            "Ref", parent=base["Normal"], fontSize=8.5, leading=11.5,
            textColor=colors.HexColor("#475569"), spaceBefore=4,
        ),
    }


def _header_footer(canvas, doc, doc_id: str, title: str):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(0.75 * inch, 10.55 * inch, f"{doc_id} | AI Research Knowledge Base")
    canvas.drawRightString(7.75 * inch, 10.55 * inch, title[:58])
    canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
    canvas.line(0.75 * inch, 10.48 * inch, 7.75 * inch, 10.48 * inch)
    canvas.line(0.75 * inch, 0.58 * inch, 7.75 * inch, 0.58 * inch)
    canvas.drawString(0.75 * inch, 0.40 * inch, "Multi-Agent Research Review System — Local Verifiable Corpus")
    canvas.drawRightString(7.75 * inch, 0.40 * inch, f"Page {doc.page}")
    canvas.restoreState()


def build_pdf(doc_spec: dict, styles: dict) -> dict:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PDF_DIR / doc_spec["filename"]

    pdf = SimpleDocTemplate(
        str(out_path),
        pagesize=LETTER,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.82 * inch,
        bottomMargin=0.72 * inch,
        title=doc_spec["title"],
        author=doc_spec["authors"],
    )

    story = []
    # Cover / Page 1
    story.append(Paragraph(f"DOCUMENT ID: {doc_spec['doc_id']}  •  YEAR: {doc_spec['year']}  •  TAGS: {', '.join(doc_spec['stance_tags'])}", styles["kicker"]))
    story.append(Paragraph(doc_spec["title"], styles["title"]))
    story.append(Paragraph(f"<b>Authors / Basis:</b> {doc_spec['authors']}<br/><b>Topics:</b> {', '.join(doc_spec['topics'])}", styles["meta"]))
    story.append(Spacer(1, 0.08 * inch))

    abs_table = Table(
        [[Paragraph(f"<b>Abstract.</b> {doc_spec['abstract']}", styles["abstract_box"])]],
        colWidths=[7.0 * inch],
    )
    abs_table.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f1f5f9")),
            ("BOX", (0, 0), (-1, -1), 0.75, colors.HexColor("#94a3b8")),
            ("LEFTPADDING", (0, 0), (-1, -1), 12),
            ("RIGHTPADDING", (0, 0), (-1, -1), 12),
            ("TOPPADDING", (0, 0), (-1, -1), 10),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
        ])
    )
    story.append(abs_table)
    story.append(Spacer(1, 0.22 * inch))

    # Each section starts cleanly so page ranges are crisp and >= 24 total pages
    for idx, sec in enumerate(doc_spec["sections"]):
        if idx > 0:
            story.append(PageBreak())
        story.append(Paragraph(f"[{doc_spec['doc_id']} | {sec['section_id']}]", styles["sec_tag"]))
        story.append(Paragraph(sec["title"], styles["heading"]))
        for para in sec["body"]:
            story.append(Paragraph(para, styles["body"]))

        # Add structured expansion commentary block so each section is thorough (~1 full page)
        story.append(Spacer(1, 0.1 * inch))
        if sec.get("table"):
            t = Table(sec["table"], colWidths=[1.55 * inch, 1.85 * inch, 1.85 * inch, 1.75 * inch])
            t.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.6),
                    ("LEADING", (0, 0), (-1, -1), 11.5),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 7),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ])
            )
            story.append(t)
            story.append(Spacer(1, 0.16 * inch))

        if sec.get("key_point"):
            kp = Table(
                [[Paragraph(f"Key Empirical Takeaway: {sec['key_point']}", styles["key"])]],
                colWidths=[7.0 * inch],
            )
            kp.setStyle(
                TableStyle([
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#eff6ff")),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor("#2563eb")),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#bfdbfe")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 12),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                    ("TOPPADDING", (0, 0), (-1, -1), 9),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                ])
            )
            story.append(kp)
            story.append(Spacer(1, 0.14 * inch))

        story.append(
            Paragraph(
                f"<b>Section Analytical Note ({sec['section_id']}):</b> Evidence cited from this section must preserve "
                f"document identifier {doc_spec['doc_id']}, section code {sec['section_id']}, and its printed page number. "
                f"Automated Critics evaluating claims drawn from {doc_spec['doc_id']} should check whether caveats, "
                f"baseline configurations, or contradicting studies in sibling documents alter applicability.",
                styles["body"],
            )
        )
        if sec.get("references"):
            story.append(Paragraph("<b>References:</b> " + "; ".join(sec["references"]), styles["ref"]))

    on_page = lambda canvas, doc: _header_footer(canvas, doc, doc_spec["doc_id"], doc_spec["title"])
    pdf.build(story, onFirstPage=on_page, onLaterPages=on_page)

    return {
        "doc_id": doc_spec["doc_id"],
        "filename": doc_spec["filename"],
        "title": doc_spec["title"],
        "authors": doc_spec["authors"],
        "year": doc_spec["year"],
        "topics": doc_spec["topics"],
        "stance_tags": doc_spec["stance_tags"],
        "abstract": doc_spec["abstract"],
        "expected_sections": [
            {
                "section_id": s["section_id"],
                "title": s["title"],
                "key_findings": ([s["key_point"]] if s.get("key_point") else []),
                "references": s.get("references", []),
            }
            for s in doc_spec["sections"]
        ],
    }


def main() -> int:
    styles = _styles()
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    metadata = [build_pdf(doc, styles) for doc in DOCUMENTS]
    META_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # Verify page counts using pypdf
    from pypdf import PdfReader
    total_pages = 0
    for m in metadata:
        p = PDF_DIR / m["filename"]
        n = len(PdfReader(str(p)).pages)
        total_pages += n
        print(f"Generated {m['doc_id']}: {p.name} ({n} pages)")
    print(f"Total KB documents: {len(metadata)}, Total PDF pages: {total_pages}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
