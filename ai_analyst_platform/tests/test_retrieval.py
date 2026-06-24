"""
Tests for the retrieval pipeline (no API key required).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.retrieval.embedder import Embedder
from src.retrieval.vector_store import VectorStore
from src.retrieval.retriever import BM25, Retriever

SAMPLE_DOCS = [
    {
        "id": "d1",
        "text": "Revenue declined 12% in Q3 due to reduced enterprise spending.",
        "metadata": {"source": "report.pdf"},
    },
    {
        "id": "d2",
        "text": "Customer churn increased from 4% to 6.8% in the third quarter.",
        "metadata": {"source": "cs_report.pdf"},
    },
    {
        "id": "d3",
        "text": "The AI roadmap includes a new analytics dashboard for 2025.",
        "metadata": {"source": "roadmap.pdf"},
    },
]


# -----------------------------------------------------------------------
# Embedder tests
# -----------------------------------------------------------------------

class TestEmbedder:
    def setup_method(self):
        self.emb = Embedder()

    def test_embed_single(self):
        vec = self.emb.embed("quarterly revenue")
        assert vec.shape == (384,)
        # L2-normalised: norm ≈ 1
        import numpy as np
        assert abs(float(np.linalg.norm(vec)) - 1.0) < 0.05

    def test_embed_batch(self):
        vecs = self.emb.embed_batch(["hello", "world", "data"])
        assert vecs.shape == (3, 384)

    def test_different_texts_differ(self):
        import numpy as np
        v1 = self.emb.embed("revenue decline")
        v2 = self.emb.embed("employee happiness survey")
        sim = float(v1 @ v2)
        assert sim < 0.99  # they should not be identical


# -----------------------------------------------------------------------
# VectorStore tests
# -----------------------------------------------------------------------

class TestVectorStore:
    def setup_method(self):
        self.emb = Embedder()
        self.store = VectorStore(self.emb)
        self.store.add_documents(SAMPLE_DOCS)

    def test_length(self):
        assert len(self.store) == 3

    def test_search_returns_results(self):
        results = self.store.search("revenue Q3", top_k=2)
        assert len(results) > 0

    def test_search_top_k(self):
        results = self.store.search("any query", top_k=1)
        assert len(results) <= 1

    def test_score_in_results(self):
        results = self.store.search("churn customer", top_k=3)
        for r in results:
            assert "score" in r
            assert r["score"] >= 0


# -----------------------------------------------------------------------
# BM25 tests
# -----------------------------------------------------------------------

class TestBM25:
    def setup_method(self):
        self.bm25 = BM25()
        texts = [d["text"] for d in SAMPLE_DOCS]
        self.bm25.index(texts)

    def test_rank_length(self):
        ranked = self.bm25.rank("revenue decline", top_k=3)
        assert len(ranked) == 3

    def test_relevant_doc_ranked_higher(self):
        ranked = self.bm25.rank("revenue declined Q3", top_k=3)
        top_idx = ranked[0][0]
        # doc 0 is about revenue
        assert top_idx == 0


# -----------------------------------------------------------------------
# Retriever (hybrid) tests
# -----------------------------------------------------------------------

class TestRetriever:
    def setup_method(self):
        emb = Embedder()
        store = VectorStore(emb)
        self.retriever = Retriever(store)
        self.retriever.index_documents(SAMPLE_DOCS)

    def test_retrieve_returns_list(self):
        results = self.retriever.retrieve("Q3 revenue", top_k=2)
        assert isinstance(results, list)
        assert len(results) <= 2

    def test_retrieve_has_rrf_score(self):
        results = self.retriever.retrieve("churn customer", top_k=3)
        for r in results:
            assert "rrf_score" in r

    def test_format_context(self):
        results = self.retriever.retrieve("roadmap 2025", top_k=2)
        ctx = self.retriever.format_context(results)
        assert "Source:" in ctx
        assert len(ctx) > 10
