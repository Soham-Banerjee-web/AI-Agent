"""
Vector Store (FAISS)
--------------------
Persistent, in-process vector index backed by FAISS flat L2.
Documents are stored as JSON alongside the binary index.

Usage:
    store = VectorStore(embedder)
    store.add_documents([{"id": "1", "text": "...", "metadata": {...}}])
    results = store.search("quarterly revenue", top_k=5)
    store.save("data/index")
    store.load("data/index")
"""

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)


class VectorStore:
    """
    FAISS-backed vector store with JSON document persistence.

    Falls back to a brute-force numpy cosine search when faiss-cpu
    is not installed (keeps the pipeline runnable in minimal envs).
    """

    def __init__(self, embedder):
        self.embedder = embedder
        self._dim = embedder.dim
        self._docs: list[dict] = []          # raw documents
        self._index = None                   # faiss or None
        self._use_faiss = self._try_init_faiss()

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def add_documents(self, documents: list[dict[str, Any]]):
        """
        Add documents to the index.

        Each document must have:
            - "id":   unique string identifier
            - "text": the content to embed
            - "metadata": (optional) arbitrary dict
        """
        if not documents:
            return

        texts = [d["text"] for d in documents]
        vectors = self.embedder.embed_batch(texts)

        if self._use_faiss:
            self._index.add(vectors)
        else:
            # store raw vectors alongside docs
            for i, doc in enumerate(documents):
                doc["_vec"] = vectors[i].tolist()

        self._docs.extend(documents)
        logger.info(f"Indexed {len(documents)} documents. Total: {len(self._docs)}")

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.0,
    ) -> list[dict]:
        """
        Return the top-k most similar documents to *query*.
        Each result dict includes the original document plus a 'score' key.
        """
        if not self._docs:
            return []

        q_vec = self.embedder.embed(query).reshape(1, -1)

        if self._use_faiss:
            distances, indices = self._index.search(q_vec, min(top_k, len(self._docs)))
            results = []
            for dist, idx in zip(distances[0], indices[0]):
                if idx == -1:
                    continue
                score = float(1 / (1 + dist))   # convert L2 distance → similarity
                if score >= score_threshold:
                    results.append({**self._docs[idx], "score": score})
            return results
        else:
            return self._numpy_search(q_vec[0], top_k, score_threshold)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        docs_path = os.path.join(path, "docs.json")
        with open(docs_path, "w") as f:
            # strip _vec from docs before saving (faiss holds the vectors)
            clean = [{k: v for k, v in d.items() if k != "_vec"} for d in self._docs]
            json.dump(clean, f, indent=2)

        if self._use_faiss:
            import faiss
            faiss.write_index(self._index, os.path.join(path, "index.faiss"))
        logger.info(f"Vector store saved to {path}")

    def load(self, path: str):
        docs_path = os.path.join(path, "docs.json")
        faiss_path = os.path.join(path, "index.faiss")

        if not os.path.exists(docs_path):
            raise FileNotFoundError(f"No vector store found at {path}")

        with open(docs_path) as f:
            self._docs = json.load(f)

        if self._use_faiss and os.path.exists(faiss_path):
            import faiss
            self._index = faiss.read_index(faiss_path)
            logger.info(f"Loaded FAISS index with {self._index.ntotal} vectors.")
        else:
            # Re-embed (numpy fallback)
            texts = [d["text"] for d in self._docs]
            vectors = self.embedder.embed_batch(texts)
            for i, doc in enumerate(self._docs):
                doc["_vec"] = vectors[i].tolist()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _try_init_faiss(self) -> bool:
        try:
            import faiss
            self._index = faiss.IndexFlatL2(self._dim)
            return True
        except ImportError:
            logger.warning("faiss-cpu not installed; using numpy brute-force search.")
            return False

    def _numpy_search(
        self, q_vec: np.ndarray, top_k: int, threshold: float
    ) -> list[dict]:
        vecs = np.array([d["_vec"] for d in self._docs], dtype=np.float32)
        scores = vecs @ q_vec  # cosine similarity (vecs are L2-normalised)
        top_idx = np.argsort(scores)[::-1][:top_k]
        results = []
        for idx in top_idx:
            score = float(scores[idx])
            if score >= threshold:
                results.append({**self._docs[idx], "score": score})
        return results

    def __len__(self) -> int:
        return len(self._docs)
