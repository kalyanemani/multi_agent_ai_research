"""Tests for true Hybrid RAG (BM25 + persistent ChromaDB + RRF k=60) and graceful fallback."""
from __future__ import annotations

from app.core.config import settings
from mcp_server.kb_index import KnowledgeBaseIndex, reciprocal_rank_fusion


def test_reciprocal_rank_fusion_promotes_shared_top_hit():
    bm25 = [("DOC-01:SEC-1.2", 8.5), ("DOC-02:SEC-2.1", 6.2), ("DOC-03:SEC-3.1", 4.1)]
    dense = [("DOC-01:SEC-1.2", 0.91), ("DOC-04:SEC-4.2", 0.88), ("DOC-02:SEC-2.1", 0.80)]
    fused = reciprocal_rank_fusion(bm25, dense, k=60)
    assert fused[0][0] == "DOC-01:SEC-1.2"
    assert fused[0][2] == 8.5
    assert fused[0][3] == 0.91
    assert fused[1][0] == "DOC-02:SEC-2.1"


def test_kb_search_falls_back_gracefully_without_ollama(tmp_path):
    kb = KnowledgeBaseIndex(
        pdf_dir=settings.pdf_dir,
        index_path=tmp_path / "idx.json",
        chroma_dir=tmp_path / "chroma_empty",
        ollama_base_url="http://127.0.0.1:19999",  # unreachable
        hybrid_enabled=True,
    )
    res = kb.search("hybrid retrieval BM25 RRF reranking", top_k=3)
    assert res["total_hits"] >= 1
    assert res["retrieval_mode"] == "bm25_fallback"
    assert res["hits"][0]["bm25_score"] is not None
    assert res["hits"][0]["rrf_score"] is not None
