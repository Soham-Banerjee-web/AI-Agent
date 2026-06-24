"""
Hybrid Retriever
----------------
Combines dense vector search (FAISS) with BM25-style keyword matching
and re-ranks results using Reciprocal Rank Fusion (RRF).

Usage:
    retriever = Retriever(vector_store)
    retriever.index_documents(docs)
    results = retriever.retrieve("revenue decline Q3", top_k=3)
    context = retriever.format_context(results)
"""

import logging
import math
import re
from collections import defaultdict
from typing import Any

logger = logging.getLogger(__name__)


class BM25:
    """Minimal BM25 implementation (no external dependencies)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._corpus: list[list[str]] = []
        self._idf: dict[str, float] = {}
        self._avgdl: float = 0.0
        self._N: int = 0

    def index(self, texts: list[str]):
        self._corpus = [self._tokenise(t) for t in texts]
        self._N = len(self._corpus)
        self._avgdl = sum(len(d) for d in self._corpus) / max(self._N, 1)
        self._build_idf()

    def score(self, query: str, doc_idx: int) -> float:
        tokens = self._tokenise(query)
        doc = self._corpus[doc_idx]
        tf_counts: dict[str, int] = defaultdict(int)
        for tok in doc:
            tf_counts[tok] += 1
        dl = len(doc)

        score = 0.0
        for tok in tokens:
            if tok not in self._idf:
                continue
            tf = tf_counts[tok]
            idf = self._idf[tok]
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
            score += idf * numerator / denominator
        return score

    def rank(self, query: str, top_k: int) -> list[tuple[int, float]]:
        scores = [(i, self.score(query, i)) for i in range(self._N)]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]

    def _build_idf(self):
        df: dict[str, int] = defaultdict(int)
        for doc in self._corpus:
            for tok in set(doc):
                df[tok] += 1
        for tok, freq in df.items():
            self._idf[tok] = math.log((self._N - freq + 0.5) / (freq + 0.5) + 1)

    @staticmethod
    def _tokenise(text: str) -> list[str]:
        return re.findall(r"\b\w+\b", text.lower())


class Retriever:
    """
    Hybrid retriever: dense (FAISS) + sparse (BM25) → RRF fusion.
    """

    def __init__(self, vector_store, rrf_k: int = 60):
        self.vector_store = vector_store
        self.rrf_k = rrf_k
        self._bm25 = BM25()
        self._docs: list[dict] = []

    # ------------------------------------------------------------------
    # Indexing
    # ------------------------------------------------------------------

    def index_documents(self, documents: list[dict[str, Any]]):
        """Index documents into both vector store and BM25."""
        self.vector_store.add_documents(documents)
        self._docs = list(self.vector_store._docs)   # keep in sync
        texts = [d["text"] for d in self._docs]
        self._bm25.index(texts)
        logger.info(f"Retriever indexed {len(self._docs)} documents.")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        """
        Retrieve top-k documents using RRF-fused dense + sparse scores.
        """
        fetch_k = min(top_k * 3, len(self._docs))

        # Dense retrieval
        dense_results = self.vector_store.search(query, top_k=fetch_k)
        dense_ids = {r["id"]: rank for rank, r in enumerate(dense_results)}

        # Sparse retrieval (BM25)
        bm25_ranked = self._bm25.rank(query, top_k=fetch_k)
        sparse_ids = {self._docs[idx]["id"]: rank for rank, (idx, _) in enumerate(bm25_ranked)}

        # All candidate IDs
        all_ids = set(dense_ids) | set(sparse_ids)

        # RRF fusion
        def rrf_score(doc_id: str) -> float:
            dense_rank = dense_ids.get(doc_id, fetch_k)
            sparse_rank = sparse_ids.get(doc_id, fetch_k)
            return 1 / (self.rrf_k + dense_rank) + 1 / (self.rrf_k + sparse_rank)

        ranked = sorted(all_ids, key=rrf_score, reverse=True)[:top_k]

        # Build result list preserving scores
        id_to_doc = {d["id"]: d for d in self._docs}
        results = []
        for rank, doc_id in enumerate(ranked):
            if doc_id in id_to_doc:
                doc = dict(id_to_doc[doc_id])
                doc["rrf_score"] = rrf_score(doc_id)
                results.append(doc)

        return results

    # ------------------------------------------------------------------
    # Context formatting for LLM prompts
    # ------------------------------------------------------------------

    def format_context(self, results: list[dict], max_chars: int = 3000) -> str:
        """
        Format retrieved documents as a numbered context block for LLM prompts.
        """
        if not results:
            return "No relevant context found."

        parts = []
        total_chars = 0
        for i, doc in enumerate(results, 1):
            snippet = doc["text"][:500]
            meta = doc.get("metadata", {})
            source = meta.get("source", "unknown")
            entry = f"[{i}] Source: {source}\n{snippet}"
            total_chars += len(entry)
            if total_chars > max_chars:
                break
            parts.append(entry)

        return "\n\n".join(parts)
