# Eval summary: agent / hybrid_rerank / qwen2.5:7b-instruct

Run at 2026-11-29 20:38:03 on 40 questions (35 with gold docs). Judge: qwen2.5:7b-instruct.

| metric | value |
|---|---|
| accuracy | 0.725 |
| false_refusal_rate | 0.0286 |
| correct_refusal_rate | 0.6 |
| citation_precision | 0.6559 |
| validation_error_rate | 0.1 |
| tokens_in_mean | 4646.3 |
| tokens_out_mean | 153.75 |
| tool_calls_mean | 1.1 |
| cost_usd_api_equiv_total | 0.0 |
| latency mean (s) | 32.7516 |
| latency p50 (s) | 31.733 |
| latency p95 (s) | 47.983 |
| recall@1 | 0.7714 |
| hit@1 | 0.8 |
| recall@3 | 0.9143 |
| hit@3 | 0.9429 |
| recall@5 | 0.9143 |
| hit@5 | 0.9429 |
| recall@10 | 0.9143 |
| hit@10 | 0.9429 |
| mrr | 0.8667 |

| type | n | accuracy |
|---|---|---|
| calc | 2 | 1.0 |
| date | 2 | 0.5 |
| factual | 28 | 0.8214 |
| injection | 3 | 0.3333 |
| multi_doc | 1 | 0.0 |
| unanswerable | 4 | 0.5 |
