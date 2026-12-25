"""True Hybrid RAG Knowledge Base Indexer: Okapi BM25 + Persistent ChromaDB (Ollama bge-m3) + RRF (k=60).

Gracefully degrades to BM25-only if ChromaDB or local Ollama embeddings are unreachable,
so offline evaluators never crash while local/GPU environments get full semantic+lexical hybrid RAG.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
    "had", "not", "but", "can", "will", "into", "over", "under", "more", "than", "when", "what",
    "which", "their", "they", "them", "these", "those", "such", "also", "been", "being", "about",
    "using", "used", "use", "its", "our", "your", "how", "why", "who", "does", "did", "all",
    "any", "may", "might", "could", "should", "would", "only", "most", "both", "each", "between",
    "among", "across", "must", "very", "often", "well", "while", "where", "there", "here",
}

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-_+\.]*")
COLLECTION_NAME = "ai_research_kb"


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in TOKEN_RE.findall(text.lower()):
        if len(tok) < 2 or tok in STOPWORDS:
            continue
        if len(tok) > 4 and tok.endswith("s") and not tok.endswith("ss"):
            tokens.append(tok[:-1])
        else:
            tokens.append(tok)
    return tokens


def reciprocal_rank_fusion(
    bm25_ranked: list[tuple[str, float]],
    dense_ranked: list[tuple[str, float]],
    *,
    k: int = 60,
) -> list[tuple[str, float, Optional[float], Optional[float]]]:
    """Fuse sparse BM25 and dense ChromaDB rankings using RRF(d) = sum 1 / (k + rank_r(d)).

    Returns list of (section_key, rrf_score, bm25_score, dense_score) sorted descending by rrf_score.
    """
    rrf_scores: dict[str, float] = {}
    bm25_map: dict[str, float] = {}
    dense_map: dict[str, float] = {}

    for rank, (key, score) in enumerate(bm25_ranked, start=1):
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (k + rank))
        bm25_map[key] = score

    for rank, (key, score) in enumerate(dense_ranked, start=1):
        rrf_scores[key] = rrf_scores.get(key, 0.0) + (1.0 / (k + rank))
        dense_map[key] = score

    fused = [
        (key, round(rrf_scores[key], 6), bm25_map.get(key), dense_map.get(key))
        for key in rrf_scores
    ]
    fused.sort(key=lambda x: x[1], reverse=True)
    return fused


def embed_texts_ollama(
    texts: list[str],
    *,
    base_url: str = "http://127.0.0.1:11434",
    model: str = "bge-m3",
    timeout_read: float = 90.0,
    batch_size: int = 4,
) -> list[list[float]]:
    """Compute dense embeddings via local Ollama in small CPU-friendly batches (zero paid APIs)."""
    timeout = httpx.Timeout(connect=1.5, read=timeout_read, write=10.0, pool=2.0)
    url_batch = f"{base_url.rstrip('/')}/api/embed"
    url_single = f"{base_url.rstrip('/')}/api/embeddings"
    all_embs: list[list[float]] = []

    with httpx.Client(timeout=timeout) as client:
        for i in range(0, len(texts), max(1, batch_size)):
            chunk = texts[i : i + max(1, batch_size)]
            resp = client.post(url_batch, json={"model": model, "input": chunk})
            if resp.status_code == 200:
                data = resp.json()
                embs = data.get("embeddings")
                if embs and len(embs) == len(chunk):
                    all_embs.extend(embs)
                    continue
            # Fallback for older Ollama /api/embeddings endpoint
            for t in chunk:
                r2 = client.post(url_single, json={"model": model, "prompt": t})
                r2.raise_for_status()
                all_embs.append(r2.json()["embedding"])
    return all_embs


class KnowledgeBaseIndex:
    """Hybrid retriever combining Okapi BM25 + persistent ChromaDB dense vectors (bge-m3) via RRF."""

    def __init__(
        self,
        pdf_dir: Path,
        index_path: Path,
        chroma_dir: Optional[Path] = None,
        ollama_base_url: Optional[str] = None,
        embed_model: Optional[str] = None,
        rrf_k: int = 60,
        hybrid_enabled: bool = True,
    ):
        self.pdf_dir = Path(pdf_dir)
        self.index_path = Path(index_path)
        self.meta_path = self.index_path.parent / "kb_metadata.json"
        self.chroma_dir = Path(chroma_dir) if chroma_dir else (self.index_path.parent.parent / "chroma_db")
        self.ollama_base_url = ollama_base_url or os.environ.get("MCP_OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.embed_model = embed_model or os.environ.get("MCP_OLLAMA_EMBED_MODEL", "bge-m3")
        self.rrf_k = rrf_k
        self.hybrid_enabled = hybrid_enabled

        self.documents: list[dict[str, Any]] = []
        self.sections: list[dict[str, Any]] = []
        self._sec_by_key: dict[str, dict[str, Any]] = {}
        self._doc_freqs: Counter[str] = Counter()
        self._section_tokens: list[list[str]] = []
        self._avg_len: float = 1.0
        self._chroma_client: Any = None
        self._chroma_collection: Any = None
        self.load_or_build()

    @staticmethod
    def _section_key(sec: dict[str, Any]) -> str:
        return f"{sec['doc_id'].upper()}:{sec['section_id'].upper()}"

    def _get_chroma_collection(self, create_if_missing: bool = False) -> Any:
        if self._chroma_collection is not None:
            return self._chroma_collection
        if not self.hybrid_enabled:
            return None
        try:
            import chromadb
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            if self._chroma_client is None:
                self._chroma_client = chromadb.PersistentClient(path=str(self.chroma_dir))
            if create_if_missing:
                self._chroma_collection = self._chroma_client.get_or_create_collection(
                    name=COLLECTION_NAME,
                    metadata={"hnsw:space": "cosine", "embedding_model": self.embed_model},
                )
            else:
                self._chroma_collection = self._chroma_client.get_collection(name=COLLECTION_NAME)
            return self._chroma_collection
        except Exception as exc:
            logger.debug("ChromaDB collection unavailable (%s)", exc)
            return None

    def get_retrieval_status(self) -> dict[str, Any]:
        col = self._get_chroma_collection(create_if_missing=False)
        count = 0
        if col is not None:
            try:
                count = int(col.count())
            except Exception:
                count = 0
        return {
            "vector_db": "chromadb" if col is not None else "none",
            "chroma_path": str(self.chroma_dir),
            "collection_name": COLLECTION_NAME,
            "vector_count": count,
            "embedding_model": self.embed_model,
            "rrf_k": self.rrf_k,
            "hybrid_ready": bool(self.hybrid_enabled and col is not None and count > 0),
        }

    def load_or_build(self, force_rebuild: bool = False) -> None:
        if not force_rebuild and self.index_path.exists():
            data = json.loads(self.index_path.read_text(encoding="utf-8"))
            self.documents = data.get("documents", [])
            self.sections = data.get("sections", [])
            self._build_bm25_stats()
            if self.documents and self.sections:
                return
        self.rebuild()

    def rebuild(self, parallel: bool = True, build_vectors: bool = True) -> dict[str, Any]:
        meta_by_file: dict[str, dict[str, Any]] = {}
        if self.meta_path.exists():
            for m in json.loads(self.meta_path.read_text(encoding="utf-8")):
                meta_by_file[m["filename"]] = m

        pdf_files = sorted(self.pdf_dir.glob("*.pdf"))
        work_items = [
            {"pdf_path": str(pdf_path), "meta": meta_by_file.get(pdf_path.name, {})}
            for pdf_path in pdf_files
        ]

        documents: list[dict[str, Any]] = []
        sections: list[dict[str, Any]] = []

        if parallel and len(work_items) > 1:
            from app.core.concurrency import parse_pdf_worker, run_cpu_parallel
            parsed_results, build_stats = run_cpu_parallel(parse_pdf_worker, work_items)
        else:
            from app.core.concurrency import parse_pdf_worker
            parsed_results = [parse_pdf_worker(item) for item in work_items]
            build_stats = {"executor": "inline", "workers": 1, "items": len(work_items), "wall_ms": 0, "distinct_pids": 1}

        for res in parsed_results:
            documents.append(res["document"])
            sections.extend(res["sections"])

        self.documents = documents
        self.sections = sections
        self._build_bm25_stats()
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps({"documents": self.documents, "sections": self.sections}, indent=2),
            encoding="utf-8",
        )

        vector_stats: dict[str, Any] = {"indexed": False, "vector_db": "none", "count": 0}
        if build_vectors and self.hybrid_enabled and self.sections:
            vector_stats = self.build_chroma_vectors()

        return {
            "document_count": len(self.documents),
            "section_count": len(self.sections),
            "total_pages": sum(d["page_count"] for d in self.documents),
            "build_stats": build_stats,
            "vector_stats": vector_stats,
        }

    def build_chroma_vectors(self) -> dict[str, Any]:
        """Embed all sections with local Ollama bge-m3 and upsert into persistent ChromaDB."""
        try:
            texts = [
                f"{s['doc_title']} | {s['section_title']} | Topics: {', '.join(s.get('topics', []))}\n"
                f"{' '.join(s.get('key_findings', []))}\n{s['content'][:1600]}"
                for s in self.sections
            ]
            embeddings = embed_texts_ollama(
                texts,
                base_url=self.ollama_base_url,
                model=self.embed_model,
            )
            col = self._get_chroma_collection(create_if_missing=True)
            if col is None:
                return {"indexed": False, "vector_db": "none", "count": 0, "error": "chromadb unavailable"}

            ids = [self._section_key(s) for s in self.sections]
            metadatas = [
                {
                    "doc_id": s["doc_id"],
                    "section_id": s["section_id"],
                    "doc_title": s["doc_title"],
                    "section_title": s["section_title"],
                    "page_range": s["page_range"],
                    "stance_tags": ",".join(s.get("stance_tags", [])),
                }
                for s in self.sections
            ]
            col.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
            count = int(col.count())
            dim = len(embeddings[0]) if embeddings else 0
            return {
                "indexed": True,
                "vector_db": "chromadb",
                "embedding_model": self.embed_model,
                "dimension": dim,
                "count": count,
                "chroma_path": str(self.chroma_dir),
            }
        except Exception as exc:
            logger.warning("Could not build ChromaDB vectors (%s); BM25 fallback remains active", exc)
            return {"indexed": False, "vector_db": "none", "count": 0, "error": str(exc)}

    def _build_bm25_stats(self) -> None:
        self._section_tokens = []
        self._doc_freqs = Counter()
        self._sec_by_key = {}
        for s in self.sections:
            self._sec_by_key[self._section_key(s)] = s
            weighted = " ".join(
                [
                    s["doc_title"],
                    s["section_title"],
                    s["section_title"],
                    " ".join(s.get("topics", [])),
                    " ".join(s.get("key_findings", [])),
                    s["content"],
                ]
            )
            toks = tokenize(weighted)
            self._section_tokens.append(toks)
            for unique_tok in set(toks):
                self._doc_freqs[unique_tok] += 1
        total_len = sum(len(t) for t in self._section_tokens)
        self._avg_len = (total_len / len(self._section_tokens)) if self._section_tokens else 1.0

    def list_documents(self) -> list[dict[str, Any]]:
        return [
            {
                "doc_id": d["doc_id"],
                "title": d["title"],
                "authors": d["authors"],
                "year": d["year"],
                "page_count": d["page_count"],
                "topics": d["topics"],
                "section_count": d["section_count"],
                "source_file": d["source_file"],
            }
            for d in self.documents
        ]

    def _search_bm25(
        self,
        query: str,
        *,
        limit: int = 12,
        doc_id_filter: Optional[str] = None,
    ) -> list[tuple[str, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.sections:
            return []
        N = len(self.sections)
        k1, b = 1.5, 0.75
        q_set = set(q_tokens)
        scored: list[tuple[str, float]] = []

        for idx, sec in enumerate(self.sections):
            if doc_id_filter and sec["doc_id"].upper() != doc_id_filter.upper():
                continue
            toks = self._section_tokens[idx]
            if not toks:
                continue
            tf = Counter(toks)
            dl = len(toks)
            score = 0.0
            matched_terms = 0
            for term in q_set:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                matched_terms += 1
                df = self._doc_freqs.get(term, 0)
                idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
                denom = f + k1 * (1.0 - b + b * dl / self._avg_len)
                score += idf * ((f * (k1 + 1.0)) / denom)
            if score <= 0:
                continue
            coverage = matched_terms / max(1, len(q_set))
            q_low = query.lower()
            content_low = (sec["doc_title"] + " " + sec["section_title"] + " " + sec["content"]).lower()
            phrase_boost = 1.25 if (len(q_low) >= 6 and q_low in content_low) else 1.0
            final_score = round(score * (0.65 + 0.35 * coverage) * phrase_boost, 4)
            if final_score >= 1.2:
                scored.append((self._section_key(sec), final_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:limit]

    def _search_chroma_dense(
        self,
        query: str,
        *,
        limit: int = 12,
        doc_id_filter: Optional[str] = None,
    ) -> list[tuple[str, float]]:
        col = self._get_chroma_collection(create_if_missing=False)
        if col is None:
            return []
        try:
            if int(col.count()) == 0:
                return []
            q_emb = embed_texts_ollama(
                [query],
                base_url=self.ollama_base_url,
                model=self.embed_model,
                timeout_read=8.0,
            )[0]
            kwargs: dict[str, Any] = {
                "query_embeddings": [q_emb],
                "n_results": min(limit, int(col.count())),
                "include": ["distances"],
            }
            if doc_id_filter:
                kwargs["where"] = {"doc_id": doc_id_filter.upper()}
            res = col.query(**kwargs)
            ids = (res.get("ids") or [[]])[0]
            dists = (res.get("distances") or [[]])[0]
            out: list[tuple[str, float]] = []
            for key, dist in zip(ids, dists):
                # Convert cosine distance [0, 2] -> cosine similarity [-1, 1]
                sim = round(1.0 - float(dist), 4)
                # Filter weak unrelated semantic hits so out-of-scope queries stay safely refused
                if sim >= 0.42 and key in self._sec_by_key:
                    out.append((key, sim))
            return out
        except Exception as exc:
            logger.debug("ChromaDB dense search skipped (%s)", exc)
            return []

    def search(self, query: str, top_k: int = 5, doc_id_filter: Optional[str] = None) -> dict[str, Any]:
        if not query or not self.sections:
            return {
                "query": query,
                "total_hits": 0,
                "hits": [],
                "searched_documents": len(self.documents),
                "retrieval_mode": "none",
                "vector_db": "none",
                "embedding_model": None,
            }

        k_limit = max(1, min(top_k, 12))
        q_set = set(tokenize(query))
        bm25_ranked = self._search_bm25(query, limit=max(10, k_limit * 2), doc_id_filter=doc_id_filter)
        dense_ranked = self._search_chroma_dense(query, limit=max(10, k_limit * 2), doc_id_filter=doc_id_filter)

        if dense_ranked:
            mode = "hybrid_bm25_chromadb_rrf"
            vec_db = "chromadb"
            emb_model: Optional[str] = self.embed_model
            fused = reciprocal_rank_fusion(bm25_ranked, dense_ranked, k=self.rrf_k)
        else:
            mode = "bm25_fallback"
            vec_db = "none"
            emb_model = None
            fused = [(key, round(1.0 / (self.rrf_k + r), 6), sc, None) for r, (key, sc) in enumerate(bm25_ranked, start=1)]

        hits = []
        for key, rrf_sc, bm25_sc, dense_sc in fused[:k_limit]:
            sec = self._sec_by_key.get(key)
            if not sec:
                continue
            # Keep `score` informative & comparable across modes
            display_score = round(bm25_sc if bm25_sc is not None else (rrf_sc * 100.0), 4)
            hits.append(
                {
                    "doc_id": sec["doc_id"],
                    "doc_title": sec["doc_title"],
                    "section_id": sec["section_id"],
                    "section_title": sec["section_title"],
                    "page_range": sec["page_range"],
                    "score": display_score,
                    "snippet": self._extract_best_snippet(sec["content"], q_set),
                    "stance_tags": sec.get("stance_tags", []),
                    "bm25_score": bm25_sc,
                    "dense_score": dense_sc,
                    "rrf_score": rrf_sc,
                }
            )

        return {
            "query": query,
            "total_hits": len(hits),
            "hits": hits,
            "searched_documents": len(self.documents),
            "retrieval_mode": mode,
            "vector_db": vec_db,
            "embedding_model": emb_model,
        }

    def get_section(self, doc_id: str, section_id: str) -> Optional[dict[str, Any]]:
        key = f"{doc_id.upper()}:{section_id.upper()}"
        sec = self._sec_by_key.get(key)
        if not sec:
            return None
        return {
            "doc_id": sec["doc_id"],
            "doc_title": sec["doc_title"],
            "section_id": sec["section_id"],
            "section_title": sec["section_title"],
            "page_range": sec["page_range"],
            "content": sec["content"],
            "key_findings": sec.get("key_findings", []),
            "stance_tags": sec.get("stance_tags", []),
            "references": sec.get("references", []),
        }

    @staticmethod
    def _extract_best_snippet(content: str, q_set: set[str], max_chars: int = 380) -> str:
        flat = re.sub(r"\s+", " ", content).strip()
        sentences = re.split(r"(?<=[.!?])\s+", flat)
        if not sentences:
            return flat[:max_chars]
        scored = []
        for s in sentences:
            s_toks = set(tokenize(s))
            overlap = len(s_toks & q_set)
            scored.append((overlap, len(s), s))
        scored.sort(key=lambda x: (x[0], -abs(x[1] - 200)), reverse=True)
        best = " ".join(s for _, _, s in scored[:2] if s)
        return best[:max_chars].strip() + ("..." if len(best) > max_chars else "")
