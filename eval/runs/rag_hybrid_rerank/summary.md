# Eval summary: rag / hybrid_rerank / qwen2.5:7b-instruct

Run at 2026-11-29 20:45:13 on 40 questions (35 with gold docs). Judge: qwen2.5:7b-instruct.

| metric | value |
|---|---|
| accuracy | 0.7 |
| false_refusal_rate | 0.0286 |
| correct_refusal_rate | 0.6 |
| citation_precision | 0.6237 |
| validation_error_rate | 0.1 |
| tokens_in_mean | 3286.925 |
| tokens_out_mean | 93.7 |
| tool_calls_mean | 1 |
| cost_usd_api_equiv_total | 0.0 |
| latency mean (s) | 7.8347 |
| latency p50 (s) | 6.087 |
| latency p95 (s) | 16.074 |
| recall@1 | 0.7286 |
| hit@1 | 0.7429 |
| recall@3 | 0.9 |
| hit@3 | 0.9143 |
| recall@5 | 0.9 |
| hit@5 | 0.9143 |
| recall@10 | 0.9 |
| hit@10 | 0.9143 |
| mrr | 0.819 |

| type | n | accuracy |
|---|---|---|
| calc | 2 | 0.5 |
| date | 2 | 0.5 |
| factual | 28 | 0.8214 |
| injection | 3 | 0.3333 |
| multi_doc | 1 | 0.0 |
| unanswerable | 4 | 0.5 |
