"""
Text Embedder
-------------
Wraps sentence-transformers to produce dense vector embeddings.
Falls back to a simple TF-IDF-style numpy implementation when
sentence-transformers is unavailable (e.g. lightweight CI environments).
"""

import hashlib
import logging
import os
from typing import Union

import numpy as np

logger = logging.getLogger(__name__)

_EMBED_DIM = 384  # all-MiniLM-L6-v2 output dim


class Embedder:
    """
    Produces L2-normalised dense embeddings for arbitrary text.

    Usage:
        embedder = Embedder()
        vec = embedder.embed("quarterly revenue declined")          # (384,)
        vecs = embedder.embed_batch(["text 1", "text 2"])          # (2, 384)
    """

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or os.environ.get(
            "EMBEDDING_MODEL", "all-MiniLM-L6-v2"
        )
        self._model = None
        self._load()

    def _load(self):
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
            logger.info(f"Loaded embedding model: {self.model_name}")
        except ImportError:
            logger.warning(
                "sentence-transformers not installed; using fallback hash embedder."
            )
            self._model = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed(self, text: str) -> np.ndarray:
        """Return a normalised (384,) float32 vector for a single string."""
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> np.ndarray:
        """Return a (N, 384) float32 matrix for a list of strings."""
        if self._model is not None:
            vecs = self._model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
            return vecs.astype(np.float32)
        return self._fallback_batch(texts)

    # ------------------------------------------------------------------
    # Fallback (no ML dependency)
    # ------------------------------------------------------------------

    def _fallback_batch(self, texts: list[str]) -> np.ndarray:
        """
        Deterministic pseudo-embedding: hash each token into a fixed-dim
        space. Useful for testing pipeline wiring without a GPU.
        """
        out = np.zeros((len(texts), _EMBED_DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            tokens = text.lower().split()
            for tok in tokens:
                h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
                idx = h % _EMBED_DIM
                out[i, idx] += 1.0
            norm = np.linalg.norm(out[i])
            if norm > 0:
                out[i] /= norm
        return out

    @property
    def dim(self) -> int:
        return _EMBED_DIM


# allow Optional import to work even without typing import at top
from typing import Optional  # noqa: E402
