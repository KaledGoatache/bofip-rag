# Team plan (4 people, freeze Wed 2 Dec 23:59, defence Thu 3 Dec)

## Owners
| Person | Owns | Speaks about |
|---|---|---|
| A (data) | `ingest.py`, `chunk.py`, `DATA_CARD.md`, reading 20 docs + 20 chunks | Corpus, cleaning, chunking choice |
| B (retrieval + eval) | `retrieve.py`, `eval/experiments.py`, retrieval table, error analysis | Hybrid search, reranking, numbers |
| C (generation + agent) | `agent.py`, `llm.py`, prompts, guardrails, telemetry | Architecture, structured output, agent trace |
| D (golden + demo) | `eval/golden.jsonl` (verify answers + gold_docs), judge spot-check, Streamlit, demo recording | Golden set, live demo, residual risks |

## Timeline
**Sun 29** (A, D) `uv run bofip all` on a Mac. A reads 20 docs / 20 chunks, adjusts chunk sizes if needed.
D runs `bofip suggest-gold` and verifies the first 20 questions (answer text + gold_docs).

**Mon 30** First full eval: `run_eval.py --mode rag --retrieval hybrid_rerank`. B runs the retrieval-only
experiments table. C checks 10 agent traces by hand (does Qwen call tools sensibly?). D finishes the 40.

**Tue 1** Error analysis: sort results.jsonl by judgement, classify the failures (retrieval miss / wrong
chunk boundary / model misread / false refusal / judge error). Fix the top cause only. Full grid
`experiments.py full`. Optional bonus: compare `bge-m3` vs `e5-base`.

**Wed 2** Fill README model digests and DATA_CARD numbers. Record the demo video. Slides.
`git tag v1.0 && git push --tags` before 23:59.

## Cut list (do not start these)
Fine-tuning, LangChain/LangGraph rewrite, a pretty UI, multi-series corpus, API comparison unless keys appear.

# Defence outline (10 min + 5 Q&A)

1. **Problem + corpus** (A, 2 min): who the user is, why TVA, 500 docs, divisions chart, what cleaning fixed.
2. **Architecture** (C, 2 min): the diagram from the README; paragraph chunking; structured output with
   S-tags; agent tools; guardrails.
3. **Evaluation** (B, 3 min): golden set composition; retrieval table (BM25 vs dense vs hybrid vs rerank);
   end-to-end table (accuracy, refusals, latency p50/p95, tokens, cost); 2-3 failure examples.
4. **Demo** (D, 2 min): one factual question, one calc (tool call visible in the trace), one injection,
   one out-of-scope. Have the recording ready.
5. **Residual risks + next steps** (D, 1 min).

Likely jury questions to prepare: why this chunk size; why RRF and not weighted sum; how do you know the
judge is right; what happens when doctrine changes; latency on the laptop; why the agent instead of plain RAG
(show the numbers, plain RAG may win on cost).
