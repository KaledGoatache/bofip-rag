"""Embedding and reranking backends (lazy-loaded, cached)."""
from __future__ import annotations

import hashlib
import re
from functools import lru_cache

import numpy as np

from .config import settings


class Embedder:
    name: str
    dim: int

    def encode_queries(self, texts: list[str]) -> np.ndarray: ...
    def encode_passages(self, texts: list[str]) -> np.ndarray: ...


class STEmbedder(Embedder):
    """sentence-transformers. E5 models need 'query: ' / 'passage: ' prefixes."""

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device=_device())
        # sentence-transformers >=5 renamed the method; support both
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()
        self.e5 = "e5" in model_name.lower()

    def _enc(self, texts, prefix):
        if self.e5:
            texts = [prefix + t for t in texts]
        return self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=len(texts) > 64)

    def encode_queries(self, texts):
        return self._enc(texts, "query: ")

    def encode_passages(self, texts):
        return self._enc(texts, "passage: ")


class HashEmbedder(Embedder):
    """Deterministic char-trigram hashing. For offline tests only, not a real baseline."""

    def __init__(self, dim: int = 256):
        self.name = f"hash-{dim}"
        self.dim = dim

    def _one(self, t: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        t = re.sub(r"\s+", " ", t.lower())
        for i in range(len(t) - 2):
            h = int(hashlib.md5(t[i : i + 3].encode()).hexdigest()[:8], 16)
            v[h % self.dim] += 1.0
        n = np.linalg.norm(v)
        return v / n if n else v

    def encode_queries(self, texts):
        return np.stack([self._one(t) for t in texts])

    encode_passages = encode_queries


def _device() -> str:
    try:
        import torch

        if torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


@lru_cache(maxsize=2)
def get_embedder(backend: str | None = None, model: str | None = None) -> Embedder:
    backend = backend or settings.embed_backend
    if backend == "hash":
        return HashEmbedder()
    return STEmbedder(model or settings.embed_model)


class Reranker:
    name = "none"

    def score(self, query: str, passages: list[str]) -> list[float]:
        return [0.0] * len(passages)


class STReranker(Reranker):
    def __init__(self, model_name: str):
        from sentence_transformers import CrossEncoder

        self.name = model_name
        self.model = CrossEncoder(model_name, device=_device(), max_length=512)

    def score(self, query, passages):
        return [float(s) for s in self.model.predict([(query, p) for p in passages], batch_size=16)]


class OverlapReranker(Reranker):
    """Token-overlap scorer for offline tests."""

    name = "overlap"

    def score(self, query, passages):
        q = set(re.findall(r"\w+", query.lower()))
        return [len(q & set(re.findall(r"\w+", p.lower()))) / (len(q) or 1) for p in passages]


@lru_cache(maxsize=2)
def get_reranker(backend: str | None = None, model: str | None = None) -> Reranker:
    backend = backend or settings.rerank_backend
    if backend == "none":
        return Reranker()
    if backend == "overlap":
        return OverlapReranker()
    return STReranker(model or settings.rerank_model)
