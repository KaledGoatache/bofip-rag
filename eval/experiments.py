"""Experiments table for the slides.

1. Retrieval-only (fast, no LLM): Recall@k / MRR / latency for every retrieval mode.
       uv run python eval/experiments.py retrieval --questions eval/golden.jsonl
2. End-to-end grid (slow): runs run_eval.py for each (mode, retrieval) and collects summaries.
       uv run python eval/experiments.py full --questions eval/golden.jsonl --grid rag:bm25 rag:hybrid_rerank agent:hybrid_rerank

Writes eval/experiments.md (+ .json).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from run_eval import load_golden, retrieval_scores  # noqa: E402
from run_eval import main as run_eval_main  # noqa: E402

from bofip_rag.retrieve import MODES, get_retriever  # noqa: E402


def retrieval_table(questions: Path, k: int = 10) -> list[dict]:
    items = [i for i in load_golden(questions) if i.get("gold_docs") and not i.get("_gold_todo")]
    if not items:
        raise SystemExit("No question with confirmed gold_docs yet. Fill gold_docs first (bofip suggest-gold helps).")
    r = get_retriever()
    rows = []
    for mode in MODES:
        scores, lats = [], []
        r.search("warmup", mode=mode)  # load models once, outside the timing
        for it in items:
            t0 = time.perf_counter()
            hits = r.search(it["question"], k=k, mode=mode)
            lats.append(time.perf_counter() - t0)
            docs = list(dict.fromkeys(h.doc_id for h in hits))
            scores.append(retrieval_scores(docs, it["gold_docs"]))
        row = {"mode": mode, "n": len(items)}
        for m in scores[0]:
            row[m] = round(statistics.mean(s[m] for s in scores), 3)
        row["latency_ms_p50"] = round(statistics.median(lats) * 1000, 1)
        rows.append(row)
        print(row)
    return rows


def md_table(rows: list[dict], cols: list[str]) -> str:
    L = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        L.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["retrieval", "full"])
    p.add_argument("--questions", type=Path, default=ROOT / "eval/golden.jsonl")
    p.add_argument("--grid", nargs="*", default=["rag:bm25", "rag:dense", "rag:hybrid", "rag:hybrid_rerank", "agent:hybrid_rerank"])
    a = p.parse_args()
    out_md = ROOT / "eval/experiments.md"

    if a.kind == "retrieval":
        rows = retrieval_table(a.questions)
        cols = ["mode", "n", "recall@1", "recall@3", "recall@5", "recall@10", "mrr", "latency_ms_p50"]
        md = "## Retrieval only\n\n" + md_table(rows, cols) + "\n"
    else:
        rows = []
        for g in a.grid:
            mode, ret = g.split(":")
            out = ROOT / f"eval/runs/{mode}_{ret}"
            run_eval_main(["--questions", str(a.questions), "--out", str(out), "--mode", mode, "--retrieval", ret])
            s = json.loads((out / "summary.json").read_text())
            rows.append({
                "config": g, "accuracy": s["accuracy"], "recall@5": s["retrieval"].get("recall@5"),
                "mrr": s["retrieval"].get("mrr"), "false_refusal": s["false_refusal_rate"],
                "correct_refusal": s["correct_refusal_rate"], "cit_precision": s["citation_precision"],
                "lat_p50_s": s["latency_s"]["p50"], "lat_p95_s": s["latency_s"]["p95"],
                "tok_in": s["tokens_in_mean"], "tok_out": s["tokens_out_mean"], "tools": s["tool_calls_mean"],
                "cost_usd": s["cost_usd_api_equiv_total"],
            })
        cols = list(rows[0])
        md = "## End to end\n\n" + md_table(rows, cols) + "\n"

    prev = out_md.read_text() if out_md.exists() else "# Experiments\n\n"
    section = md.split("\n")[0]
    if section in prev:  # replace the section
        head, _, tail = prev.partition(section)
        tail = tail.split("\n## ", 1)
        prev = head + (("## " + tail[1]) if len(tail) > 1 else "")
    out_md.write_text(prev.rstrip() + "\n\n" + md)
    (ROOT / f"eval/experiments_{a.kind}.json").write_text(json.dumps(rows, indent=2))
    print("\n" + md)


if __name__ == "__main__":
    main()
