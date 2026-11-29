"""Corpus statistics for the data card and the 'dataset' slide."""
from __future__ import annotations

import json
import random

import pandas as pd

from .config import settings


def corpus_stats(sample: int = 0, seed: int = 0) -> dict:
    docs = pd.read_parquet(settings.docs_path)
    chunks = pd.read_parquet(settings.chunks_path) if settings.chunks_path.exists() else None
    doc_len = docs["text"].str.len() // 4
    years = pd.to_datetime(docs["valid_from"], errors="coerce").dt.year
    stats = {
        "n_docs": int(len(docs)),
        "docs_per_division": docs["division"].value_counts().to_dict(),
        "doc_tokens": doc_len.describe().round(0).to_dict(),
        "docs_per_valid_from_year": years.value_counts().sort_index().to_dict(),
        "share_docs_with_numbered_paragraphs": float(docs["text"].str.contains(r"(?m)^\d{1,4}$").mean()),
    }
    if chunks is not None:
        stats.update(
            {
                "n_chunks": int(len(chunks)),
                "chunks_per_doc": chunks.groupby("doc_id").size().describe().round(1).to_dict(),
                "chunk_tokens": chunks["n_tokens"].describe().round(0).to_dict(),
            }
        )
    stats = json.loads(json.dumps(stats, default=str))
    (settings.data_dir / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))

    if sample:
        # "read your data": print random docs / chunks to eyeball before tuning chunking
        rng = random.Random(seed)
        print("\n================ RANDOM DOCS ================")
        for i in rng.sample(range(len(docs)), min(sample, len(docs))):
            d = docs.iloc[i]
            print(f"\n--- {d.doc_id} | {d.title} | {d.valid_from}\n{d.text[:800]}")
        if chunks is not None:
            print("\n================ RANDOM CHUNKS ================")
            for i in rng.sample(range(len(chunks)), min(sample, len(chunks))):
                c = chunks.iloc[i]
                print(f"\n--- {c.chunk_id} ({c.n_tokens} tok) [{c.heading}]\n{c.text[:600]}")
    return stats
