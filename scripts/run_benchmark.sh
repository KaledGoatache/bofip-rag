#!/usr/bin/env bash
# One-shot benchmark on the shared snapshot. Run from the repo root on a Mac:
#     bash scripts/run_benchmark.sh            # everything (~1-1.5 h on a 16 GB MacBook Air)
#     bash scripts/run_benchmark.sh --quick    # setup + index + smoke test + retrieval table only
# Everything it prints also goes to eval/logs/. Safe to re-run: finished steps are cheap.
set -euo pipefail
cd "$(dirname "$0")/.."
LOG=eval/logs
mkdir -p "$LOG"
MODEL=${LLM_MODEL:-qwen2.5:7b-instruct}
QUICK=${1:-}
step() { echo; echo "=== $(date +%H:%M:%S) $*" | tee -a "$LOG/run.log"; }

step "checks"
test -f data/docs.parquet || { echo "Missing data/docs.parquet (the shared 490-doc snapshot)"; exit 1; }
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
command -v ollama >/dev/null || { echo "Install Ollama first: https://ollama.com/download (or brew install ollama)"; exit 1; }
if ! curl -s localhost:11434/api/tags >/dev/null; then
  (ollama serve > "$LOG/ollama.log" 2>&1 &)
  sleep 5
fi
[ -f .env ] || cp .env.example .env

step "ollama pull $MODEL"
ollama pull "$MODEL"

step "uv sync"
uv sync

step "chunk + index (first run downloads embedding + reranker models, ~1.5 GB)"
uv run bofip chunk 2>&1 | tee "$LOG/chunk.log"
uv run bofip index 2>&1 | tee "$LOG/index.log"
uv run bofip stats --sample 20 > "$LOG/stats_sample.log" 2>&1

step "smoke test: q001 (cited answer), q027 (calc + tool call), q038 (refusal)"
for id in q001 q027 q038; do
  q=$(uv run python -c "import json,sys; print(next(json.loads(l)['question'] for l in open('eval/golden.jsonl') if l.strip() and json.loads(l)['id']=='$id'))")
  echo "--- $id: $q"
  uv run bofip ask "$q" --full > "$LOG/smoke_$id.json" 2>"$LOG/smoke_$id.err" || echo "FAILED, see $LOG/smoke_$id.err"
  uv run python -c "import json; r=json.load(open('$LOG/smoke_$id.json')); print(r['answer']); print('sources:', r['cited_sources']); print('tools:', [t['name'] for t in r['tool_calls']], '| refused:', r['refused'], '|', r['latency_s'], 's')" || true
done

step "retrieval comparison"
uv run python eval/experiments.py retrieval 2>&1 | tee "$LOG/experiments_retrieval.log"

step "exact model versions (after the smoke test, so the reranker is in the HF cache)"
{
  echo "date: $(date -u +%FT%TZ)"
  echo "machine: $(sysctl -n machdep.cpu.brand_string 2>/dev/null || uname -m), $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )) GB"
  echo "ollama: $(ollama --version 2>&1 | tail -1)"
  ollama list | grep -E "^(NAME|${MODEL%%:*})" || true
  uv run python - <<'PY'
import os
from huggingface_hub import scan_cache_dir
from bofip_rag.config import settings
want = {settings.embed_model, settings.rerank_model}
for repo in scan_cache_dir().repos:
    if repo.repo_id in want:
        revs = sorted(repo.revisions, key=lambda r: r.last_modified)
        print(f"{repo.repo_id}: commit {revs[-1].commit_hash}")
PY
} 2>&1 | tee "$LOG/versions.txt"

[ "$QUICK" = "--quick" ] && { step "quick mode done"; exit 0; }

step "eval: agent + hybrid_rerank (required run)"
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/ 2>&1 | tee "$LOG/eval_agent.log"

step "eval: plain RAG + hybrid_rerank"
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/runs/rag_hybrid_rerank \
  --mode rag --retrieval hybrid_rerank 2>&1 | tee "$LOG/eval_rag.log"

step "done. Results: eval/results.jsonl, eval/summary.json, eval/runs/rag_hybrid_rerank/, eval/experiments.md, eval/logs/"
