"""Embedding backends behind one small interface.

``HashingEmbedder`` is deterministic, dependency-light (numpy only) and needs no
network or API key, so tests and CI are reproducible. In production swap in
``SentenceTransformerEmbedder`` or a Databricks Model Serving embedding endpoint
(``DatabricksEmbedder``) without touching the rest of the pipeline.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

import numpy as np

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "is", "are", "of", "to", "and", "or", "for", "in", "on", "be", "by", "it",
         "what", "when", "how", "who", "which", "do", "does", "must", "have", "has", "with", "as", "at"}


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _stem(tok: str) -> str:
    for suf in ("ing", "ed", "es", "s"):
        if tok.endswith(suf) and len(tok) - len(suf) >= 3:
            return tok[: -len(suf)]
    return tok


class HashingEmbedder:
    """Feature-hashed unigrams + bigrams with sublinear TF, L2-normalised."""

    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str) -> list[str]:
        toks = [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]
        return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for feat in self._features(t):
                h = int.from_bytes(hashlib.md5(feat.encode()).digest()[:8], "little")
                out[i, h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        out = np.sign(out) * np.log1p(np.abs(out))  # sublinear term frequency
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)


class SentenceTransformerEmbedder:  # pragma: no cover - optional dependency
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self._m = SentenceTransformer(model)
        self.dim = self._m.get_sentence_embedding_dimension()

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._m.encode(texts, normalize_embeddings=True), dtype=np.float32)


class DatabricksEmbedder:  # pragma: no cover - needs a workspace
    """Calls a Databricks Model Serving embedding endpoint (e.g. databricks-gte-large-en).
    Host/token are read from the environment, never from code or config files."""

    def __init__(self, endpoint: str = "databricks-gte-large-en", dim: int = 1024):
        from mlflow.deployments import get_deploy_client

        if not os.environ.get("DATABRICKS_HOST"):
            raise RuntimeError("Set DATABRICKS_HOST / DATABRICKS_TOKEN (or use a CLI profile)")
        self._client, self._endpoint, self.dim = get_deploy_client("databricks"), endpoint, dim

    def embed(self, texts: list[str]) -> np.ndarray:
        resp = self._client.predict(endpoint=self._endpoint, inputs={"input": texts})
        return np.asarray([d["embedding"] for d in resp["data"]], dtype=np.float32)
