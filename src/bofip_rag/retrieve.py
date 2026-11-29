"""Indexing and hybrid retrieval: BM25 + dense (Qdrant embedded) -> RRF -> cross-encoder rerank.

Modes (each is one row of the experiments table):
    bm25            lexical only (French stemming + stopwords + accent folding)
    dense           embeddings only
    hybrid          reciprocal rank fusion of both
    hybrid_rerank   hybrid, then cross-encoder on the top `rerank_candidates`
Metadata filters: division (e.g. "DED") and since (YYYY or YYYY-MM-DD on valid_from).
"""
from __future__ import annotations

import atexit
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import bm25s
import numpy as np
import pandas as pd
import Stemmer

from .config import settings
from .models import get_embedder, get_reranker

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")
_STEMMER = Stemmer.Stemmer("french")


def fold(text: str) -> str:
    """lowercase + strip accents, so 'deductible' matches 'déductible'."""
    t = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in t if not unicodedata.combining(c))


def _tok(texts: list[str]):
    return bm25s.tokenize([fold(t) for t in texts], stopwords="fr", stemmer=_STEMMER, show_progress=False)


def _date_int(s: str | None) -> int:
    if not s:
        return 0
    digits = re.sub(r"\D", "", str(s))
    if len(digits) == 4:
        digits += "0101"
    return int(digits[:8].ljust(8, "0"))


def _collection(embed_name: str) -> str:
    return "bofip_" + re.sub(r"[^a-z0-9]+", "_", embed_name.lower()).strip("_")


def _qdrant():
    from qdrant_client import QdrantClient

    settings.index_dir.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.index_dir / "qdrant"))


# ---------------------------------------------------------------- build
def build_index() -> None:
    from qdrant_client import models as qm

    chunks = pd.read_parquet(settings.chunks_path)
    texts = chunks["index_text"].tolist()

    # BM25
    retriever = bm25s.BM25()
    retriever.index(_tok(texts), show_progress=False)
    bm25_dir = settings.index_dir / "bm25"
    bm25_dir.mkdir(parents=True, exist_ok=True)
    retriever.save(str(bm25_dir))
    print(f"BM25 index: {len(texts)} chunks -> {bm25_dir}")

    # Dense
    emb = get_embedder()
    vecs = emb.encode_passages(texts)
    client = _qdrant()
    name = _collection(emb.name)
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(name, vectors_config=qm.VectorParams(size=emb.dim, distance=qm.Distance.COSINE))
    points = [
        qm.PointStruct(
            id=i,
            vector=vecs[i].tolist(),
            payload={
                "chunk_id": r.chunk_id,
                "doc_id": r.doc_id,
                "division": r.division,
                "valid_from_int": _date_int(r.valid_from),
            },
        )
        for i, r in enumerate(chunks.itertuples())
    ]
    for s in range(0, len(points), 256):
        client.upsert(name, points[s : s + 256])
    client.close()
    (settings.index_dir / "meta.json").write_text(json.dumps({"embed_model": emb.name, "n_chunks": len(texts)}))
    print(f"Dense index: {len(points)} vectors ({emb.name}, dim {emb.dim}) -> collection {name}")


# ---------------------------------------------------------------- search
@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    boi_id: str
    title: str
    heading: str
    para_start: str
    para_end: str
    valid_from: str
    division: str
    url: str
    text: str
    score: float
    ranks: dict = field(default_factory=dict)

    def cite(self) -> str:
        p = self.para_start if self.para_start == self.para_end else f"{self.para_start}-{self.para_end}"
        return f"{self.doc_id} § {p}"

    def to_dict(self) -> dict:
        return asdict(self)


class Retriever:
    def __init__(self):
        self.chunks = pd.read_parquet(settings.chunks_path)
        self.bm25 = bm25s.BM25.load(str(settings.index_dir / "bm25"))
        self.embedder = get_embedder()
        self.client = _qdrant()
        atexit.register(self.client.close)
        self.collection = _collection(self.embedder.name)
        self._date = self.chunks["valid_from"].map(_date_int).to_numpy()
        self._div = self.chunks["division"].to_numpy()

    # -- filters
    def _mask(self, division: str | None, since: str | None) -> np.ndarray:
        m = np.ones(len(self.chunks), dtype=bool)
        if division:
            m &= self._div == division.upper()
        if since:
            m &= self._date >= _date_int(since)
        return m

    def _bm25(self, query: str, k: int, mask: np.ndarray) -> list[int]:
        n = len(self.chunks)
        idx, scores = self.bm25.retrieve(_tok([query]), k=min(n, max(k * 5, k)), show_progress=False)
        out = [int(i) for i, s in zip(idx[0], scores[0]) if mask[int(i)] and s > 0]
        return out[:k]

    def _dense(self, query: str, k: int, division: str | None, since: str | None) -> list[int]:
        from qdrant_client import models as qm

        must = []
        if division:
            must.append(qm.FieldCondition(key="division", match=qm.MatchValue(value=division.upper())))
        if since:
            must.append(qm.FieldCondition(key="valid_from_int", range=qm.Range(gte=_date_int(since))))
        qv = self.embedder.encode_queries([query])[0].tolist()
        res = self.client.query_points(
            self.collection, query=qv, limit=k, query_filter=qm.Filter(must=must) if must else None
        ).points
        return [int(p.id) for p in res]

    def search(
        self,
        query: str,
        k: int | None = None,
        mode: str = "hybrid_rerank",
        division: str | None = None,
        since: str | None = None,
        sort: str = "relevance",
    ) -> list[Hit]:
        assert mode in MODES, mode
        k = k or settings.final_k
        mask = self._mask(division, since)
        ranks: dict[int, dict] = {}

        if mode in ("bm25", "hybrid", "hybrid_rerank"):
            for r, i in enumerate(self._bm25(query, settings.bm25_k, mask)):
                ranks.setdefault(i, {})["bm25"] = r + 1
        if mode in ("dense", "hybrid", "hybrid_rerank"):
            for r, i in enumerate(self._dense(query, settings.dense_k, division, since)):
                ranks.setdefault(i, {})["dense"] = r + 1

        # reciprocal rank fusion (also orders single-retriever modes by their own rank)
        fused = {i: sum(1.0 / (settings.rrf_k + r) for r in rk.values()) for i, rk in ranks.items()}
        order = sorted(fused, key=fused.get, reverse=True)

        if mode == "hybrid_rerank" and order:
            cand = order[: settings.rerank_candidates]
            scores = get_reranker().score(query, self.chunks["index_text"].iloc[cand].tolist())
            for i, s in zip(cand, scores):
                ranks[i]["rerank_score"] = s
            order = [i for _, i in sorted(zip(scores, cand), key=lambda x: -x[0])]
            final_scores = dict(zip(cand, scores))
        else:
            final_scores = fused

        hits = []
        for i in order[:k]:
            r = self.chunks.iloc[i]
            hits.append(
                Hit(
                    chunk_id=r.chunk_id,
                    doc_id=r.doc_id,
                    boi_id=r.boi_id,
                    title=r.title,
                    heading=r.heading,
                    para_start=str(r.para_start),
                    para_end=str(r.para_end),
                    valid_from=str(r.valid_from),
                    division=str(r.division),
                    url=r.url,
                    text=r.text,
                    score=float(final_scores[i]),
                    ranks=ranks[i],
                )
            )
        if sort == "recent":  # "latest ..." questions: keep relevant hits, newest first
            hits.sort(key=lambda h: h.valid_from, reverse=True)
        return hits

    def get_document(self, doc_id: str, max_chars: int = 6000) -> dict | None:
        doc_id = doc_id.split("#")[0].strip()
        # accept the full legal id with date suffix too
        doc_id = re.sub(r"-\d{8}$", "", doc_id)
        rows = self.chunks[self.chunks["doc_id"] == doc_id]
        if rows.empty:
            return None
        parts = [f"[§ {r.para_start}{'-' + r.para_end if r.para_end != r.para_start else ''}] {r.text}" for r in rows.itertuples()]
        text = "\n".join(parts)
        return {
            "doc_id": doc_id,
            "title": rows.iloc[0].title,
            "valid_from": rows.iloc[0].valid_from,
            "url": rows.iloc[0].url,
            "text": text[:max_chars] + (" [...]" if len(text) > max_chars else ""),
            "chunk_ids": rows["chunk_id"].tolist(),
        }


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever()
