"""Command line: `uv run bofip <command>`.

    bofip all                      download -> ingest -> chunk -> index -> stats
    bofip download                 fetch the full BOFiP export into data/raw/
    bofip ingest [--raw PATH] [--serie TVA] [--divisions DED,LIQ] [--max-docs 500]
    bofip chunk
    bofip index
    bofip stats [--sample 20]      corpus numbers for the data card, prints random docs/chunks
    bofip ask "question" [--mode agent|rag] [--retrieval hybrid_rerank]
    bofip search "query" [--retrieval bm25] [--division DED] [--since 2024]
    bofip suggest-gold             propose candidate gold_docs for each golden question
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import settings


def _raw_path(arg: str | None) -> Path:
    if arg:
        return Path(arg)
    cands = sorted(settings.raw_dir.glob("bofip-vigueur.*"))
    if not cands:
        raise SystemExit("No raw file. Run `bofip download` or pass --raw path/to/export.{parquet,jsonl,csv}")
    return cands[0]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="bofip")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("download")
    d.add_argument("--format", default="parquet", choices=["parquet", "jsonl", "csv"])

    for name in ("ingest", "all"):
        i = sub.add_parser(name)
        i.add_argument("--raw")
        i.add_argument("--serie", default="TVA")
        i.add_argument("--divisions", help="comma separated, e.g. CHAMP,BASE,LIQ,DED,DECLA")
        i.add_argument("--max-docs", type=int, default=500, help="0 = no cap")
        i.add_argument("--must-include", default="eval/golden.jsonl", help="golden file whose gold_docs are always kept")
        if name == "all":
            i.add_argument("--format", default="parquet")
            i.add_argument("--skip-download", action="store_true")

    sub.add_parser("chunk")
    sub.add_parser("index")
    s = sub.add_parser("stats")
    s.add_argument("--sample", type=int, default=0)

    a = sub.add_parser("ask")
    a.add_argument("question")
    a.add_argument("--mode", default="agent", choices=["agent", "rag"])
    a.add_argument("--retrieval", default="hybrid_rerank")
    a.add_argument("--full", action="store_true", help="print the whole result dict")

    q = sub.add_parser("search")
    q.add_argument("query")
    q.add_argument("--retrieval", default="hybrid_rerank")
    q.add_argument("--division")
    q.add_argument("--since")
    q.add_argument("-k", type=int, default=6)

    g = sub.add_parser("suggest-gold")
    g.add_argument("--questions", default="eval/golden.jsonl")
    g.add_argument("--out", default="eval/golden_candidates.jsonl")

    args = p.parse_args(argv)

    if args.cmd == "download":
        from .ingest import download

        download(args.format)

    elif args.cmd in ("ingest", "all"):
        from .chunk import build_chunks
        from .ingest import build_docs, download
        from .retrieve import build_index
        from .stats import corpus_stats

        raw = None
        if args.cmd == "all" and not args.skip_download and not args.raw:
            raw = download(args.format)
        divs = args.divisions.split(",") if args.divisions else None
        must = set()
        if args.must_include and Path(args.must_include).exists():
            for line in Path(args.must_include).read_text().splitlines():
                if line.strip():
                    must |= {g for g in json.loads(line).get("gold_docs", []) if not str(g).startswith("TODO")}
        build_docs(raw or _raw_path(args.raw), serie=args.serie, divisions=divs,
                   max_docs=args.max_docs or None, must_include=must)
        if args.cmd == "all":
            build_chunks()
            build_index()
            corpus_stats()

    elif args.cmd == "chunk":
        from .chunk import build_chunks

        build_chunks()

    elif args.cmd == "index":
        from .retrieve import build_index

        build_index()

    elif args.cmd == "stats":
        from .stats import corpus_stats

        corpus_stats(sample=args.sample)

    elif args.cmd == "ask":
        from .agent import answer

        r = answer(args.question, mode=args.mode, retrieval_mode=args.retrieval)
        if args.full:
            print(json.dumps(r, ensure_ascii=False, indent=2))
        else:
            print(r["answer"])
            print("\nSources:", *r["cited_sources"], sep="\n  ")
            print(f"\n[{r['tokens_in']} tok in / {r['tokens_out']} out | {r['latency_s']}s | "
                  f"{r['n_tool_calls']} tool calls | stop={r['stop_reason']} | refused={r['refused']}]")
            if r["validation_errors"]:
                print("validation:", r["validation_errors"])

    elif args.cmd == "search":
        from .retrieve import get_retriever

        for h in get_retriever().search(args.query, k=args.k, mode=args.retrieval, division=args.division, since=args.since):
            print(f"{h.score:8.4f}  {h.cite():40s} {h.valid_from}  {h.ranks}\n          {h.text[:160]}")

    elif args.cmd == "suggest-gold":
        from .retrieve import get_retriever

        r = get_retriever()
        out = []
        for line in Path(args.questions).read_text().splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            hits = r.search(item["question"], k=8, mode="hybrid")
            cands = list(dict.fromkeys(h.doc_id for h in hits))[:5]
            titles = {h.doc_id: h.title for h in hits}
            out.append({"id": item["id"], "question": item["question"], "current_gold": item.get("gold_docs"),
                        "candidates": [{"doc_id": c, "title": titles[c]} for c in cands]})
            print(f"\n{item['id']}: {item['question']}")
            for c in cands:
                print(f"    {c:35s} {titles[c][:90]}")
        Path(args.out).write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n")
        print(f"\nWrote {args.out}. Open each candidate, confirm the answer is there, then edit gold_docs in golden.jsonl.")


if __name__ == "__main__":
    main()
