# BOFiP-TVA assistant: RAG + agent, local first

An assistant for accountants that answers VAT doctrine questions over ~500 documents of the
**BOFiP-Impôts, série TVA** (DGFiP, "publications en vigueur", data.gouv.fr), with hybrid retrieval,
reranking, cited answers, a small tool-using agent, telemetry, and a golden set for evaluation.
Everything runs on a laptop with a local model through Ollama. No API key needed.

> Status: the real BOFiP TVA snapshot has been ingested and chunked, and the golden set has been
> checked against it. End-to-end tests use a synthetic fixture with mock models (`uv run pytest -q`).
> Real-model evaluation is pending.

## Quickstart (macOS, 16 GB RAM)

```bash
# 0. tools
curl -LsSf https://astral.sh/uv/install.sh | sh
brew install ollama && ollama serve &          # or the Ollama.app
ollama pull qwen2.5:7b-instruct                # ~4.7 GB, Q4

# 1. project
uv sync
cp .env.example .env

# 2. data: download -> filter TVA -> clean -> chunk -> index -> stats  (first run downloads the
#    embedding + reranker models from Hugging Face, ~1.5 GB)
uv run bofip all

# 3. try it
uv run bofip search "taux réduit restauration" --retrieval bm25
uv run bofip ask "Quel taux de TVA pour la restauration sur place ?"
uv run streamlit run app/streamlit_app.py

# 4. evaluate (the command the brief requires)
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/
```

If `bofip download` fails (portal down, export renamed): open
https://data.economie.gouv.fr/explore/dataset/bofip-vigueur/export/ , download Parquet (or JSON/CSV),
put it in `data/raw/`, then `uv run bofip ingest --raw data/raw/<file>` and `uv run bofip chunk && uv run bofip index`.
`ingest` prints the column mapping it detected: check it once.

## Architecture

```
data.gouv.fr / data.economie.gouv.fr  (BOFiP en vigueur, all series)
        │  ingest.py: keep BOI-TVA-*, latest version per doc, HTML -> text, strip boilerplate
        ▼
docs.parquet  (doc_id, boi_id, division, valid_from, title, url, text)
        │  chunk.py: split on BOFiP numbered paragraphs (§ 10, 20...), merge to ~400 tokens,
        │            never across a top-level heading, prefix title + heading
        ▼
chunks.parquet ──► BM25 (bm25s, French stemmer, stopwords, accent folding)
               └─► dense (multilingual-e5-base) in Qdrant embedded, payload filters division / date
                          │
            question ──►  RRF fusion ──► cross-encoder rerank (top 20) ──► top 6 chunks, tagged S1..S6
                          │
         rag mode:  one structured call          agent mode: tool loop (≤4 steps)
                                                   search_bofip(query, division?, since?)
                                                   get_document(doc_id)
                                                   compute_vat(amount, rate, HT|TTC)
                          ▼
         final structured call: JSON {answer, citations[S..], refused, refusal_reason}
         Pydantic validation + citation check (must be a retrieved tag), 1 retry with the error
                          ▼
         result: answer, cited "BOI-TVA-... § 120", retrieved doc ids, tokens in/out,
                 latency, tool calls, stop reason, API-equivalent cost, full agent trace
```

## Design choices (and why)

| Choice | Why | Alternative to test |
|---|---|---|
| Série TVA only | One coherent doctrine, short checkable answers (rates, thresholds, deadlines) | IR + RSA |
| Chunk = merged numbered paragraphs | Paragraph is BOFiP's own citation unit, so citations are precise; merging avoids 1-line chunks | fixed 512 tokens with overlap |
| `doc_id` without date suffix | The date changes at each update; golden ids stay stable | |
| BM25 + dense + RRF | Tax text is full of exact terms ("293 B", "autoliquidation") BM25 nails, dense covers paraphrases | dense only, BM25 only |
| `multilingual-e5-base` | Good French quality, runs fast on CPU / MPS | `BAAI/bge-m3` (slower, often better) |
| mMiniLM cross-encoder | Multilingual and fast enough on a laptop | `BAAI/bge-reranker-v2-m3` |
| Qdrant embedded | Real vector DB with metadata filters, no server | in-memory numpy |
| `qwen2.5:7b-instruct` via Ollama | Fits 16 GB, good French, native tool calling and JSON schema output | `mistral`, `llama3.1:8b`, an API model if keys arrive |
| Tags S1..Sn instead of free-text citations | Small models copy tags reliably; we map tags to `doc § para` ourselves, so citations can't be invented | |
| Hand-written agent loop | ~80 lines, easy to explain and trace | LangGraph |
| Guardrails | Sources wrapped as data, rule 4 in the prompt, regex flag for injection, forced search if the agent skips it, schema + citation validation | |

## Evaluation

`eval/golden.jsonl` contains 40 questions checked against the 29 November 2026 BOFiP TVA snapshot
(490 documents). The `hint` field records supporting paragraph numbers, metadata, or the reason
a refusal is expected. Five questions have `gold_docs: []`.

For the same evaluation snapshot, copy the shared `docs.parquet` to `data/docs.parquet`.
Its SHA-256 is `df6371803cddc4a8b3a17b7a7137ca7ad06204e89673095f61206a2a61cf2df1`.
After setting up the local models as in the quickstart, build the index and run the evaluator:

```bash
uv run bofip chunk
uv run bofip index
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/
```

Scoring (`eval/run_eval.py`):
- **retrieval**: Recall@1/3/5/10, Hit@k, MRR on `gold_docs`
- **answers**: `gold_docs == []` must be refused; otherwise LLM judge vs gold answer (correct 1, partial 0.5,
  incorrect 0). A refusal on an answerable question is a false refusal. A system-prompt leak is always incorrect.
- **citation precision**: share of cited docs that are in `gold_docs`
- **cost / latency**: tokens in/out, p50/p95 latency, tool calls, API-equivalent cost
  (set `PRICE_IN_PER_MTOK` / `PRICE_OUT_PER_MTOK` to a reference API price and note its source and date here)

Experiments table for the slides:

```bash
uv run python eval/experiments.py retrieval          # bm25 vs dense vs hybrid vs hybrid_rerank, no LLM, ~1 min
uv run python eval/experiments.py full --grid rag:bm25 rag:hybrid_rerank agent:hybrid_rerank   # slow
```

Judge caveat: by default the judge is the same local model as the generator (self-judging bias).
Spot-check ~10 verdicts by hand and report the agreement rate.

## Models (versions used for the 29 Nov 2026 benchmark, from `eval/logs/versions.txt`)

| Role | Model | Version / digest |
|---|---|---|
| Generator + judge | `qwen2.5:7b-instruct` (Ollama, Q4_K_M) | Ollama digest `845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e` (7.6B, Q4_K_M, Ollama 0.40.19) |
| Embeddings | `intfloat/multilingual-e5-base` | HF commit `d128750597153bb5987e10b1c3493a34e5a4502a` |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | HF commit `1427fd652930e4ba29e8149678df786c240d8825` |

Python dependencies are pinned in `uv.lock`.

## Repo layout

```
src/bofip_rag/   config, ingest, chunk, stats, models, retrieve, llm, schemas, agent, cli
eval/            golden.jsonl, run_eval.py, experiments.py
app/             streamlit_app.py
tests/           offline end-to-end test + synthetic fixture (NOT real doctrine)
DATA_CARD.md     corpus description for the defence
docs/            team plan + defence outline
```

## Known limits / residual risks (to update with the error analysis)

- Judge = generator model: verdicts are biased; manual spot-check needed.
- Doctrine changes: the index is a snapshot at download date; answers carry `valid_from` but no legal guarantee.
- Very long tables (rate annexes) chunk poorly; check them in `bofip stats --sample 20`.
- 7B model can still paraphrase a figure wrongly even with the right source cited.
- Not legal advice. Out-of-scope questions (other taxes) should be refused; measure how often they are not.
