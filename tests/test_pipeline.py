"""Offline end-to-end test on the synthetic fixture (mock LLM, hash embeddings).

    uv run pytest -q
"""
import importlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests/fixtures"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    os.environ.update(DATA_DIR=str(d), EMBED_BACKEND="hash", RERANK_BACKEND="overlap", LLM_BACKEND="mock")
    sys.path.insert(0, str(ROOT / "src"))
    import bofip_rag.config as cfg

    importlib.reload(cfg)
    for m in ("ingest", "chunk", "retrieve", "agent", "llm", "models"):
        if f"bofip_rag.{m}" in sys.modules:
            importlib.reload(sys.modules[f"bofip_rag.{m}"])
    from bofip_rag import chunk, ingest, retrieve

    ingest.build_docs(FIX / "sample_bofip.jsonl")
    chunk.build_chunks()
    retrieve.build_index()
    return d


def test_parse_id():
    sys.path.insert(0, str(ROOT / "src"))
    from bofip_rag.ingest import parse_boi_id

    p = parse_boi_id("BOI-TVA-CHAMP-10-10-20120912")
    assert p == {"doc_id": "BOI-TVA-CHAMP-10-10", "serie": "TVA", "division": "CHAMP", "date": "2012-09-12"}


def test_chunks_follow_paragraphs(env):
    import pandas as pd

    c = pd.read_parquet(Path(env) / "chunks.parquet")
    assert set(c["serie"]) == {"TVA"}  # IR / RSA filtered out
    assert c["chunk_id"].is_unique
    assert (c["n_tokens"] <= 650).all()


def test_retrieval_and_filters(env):
    from bofip_rag.retrieve import get_retriever

    r = get_retriever()
    assert r.search("taux normal de TVA 20 %", mode="bm25")[0].doc_id == "BOI-TVA-LIQ-30-10"
    assert all(h.division == "DED" for h in r.search("facture", division="DED"))
    assert all(h.valid_from >= "2024" for h in r.search("tva", since="2024"))
    rec = [h.valid_from for h in r.search("tva", sort="recent")]
    assert rec == sorted(rec, reverse=True)


def test_agent_result_fields(env):
    from bofip_rag.agent import answer, compute_vat

    res = answer("Quel est le taux normal de TVA ?", mode="agent")
    for k in ("answer", "cited_sources", "retrieved_doc_ids", "tokens_in", "tokens_out", "latency_s", "tool_calls", "stop_reason"):
        assert k in res
    assert res["cited_doc_ids"] and set(res["cited_doc_ids"]) <= set(res["retrieved_doc_ids"])
    assert compute_vat(110, 10, "TTC")["TVA"] == 10.0


def test_run_eval_writes_results(env, tmp_path):
    sys.path.insert(0, str(ROOT / "eval"))
    import run_eval

    run_eval.main(["--questions", str(FIX / "golden_fixture.jsonl"), "--out", str(tmp_path)])
    rows = [json.loads(l) for l in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    assert (tmp_path / "summary.json").exists()
