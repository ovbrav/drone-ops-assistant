#!/usr/bin/env bash
# Full benchmark on the Mac with LM Studio running. Writes results/<name>/ and results/SUMMARY.md.
#   MODEL=qwen EMBED=nomic bash scripts/run_experiments.sh
set -euo pipefail
cd "$(dirname "$0")/.."
M=${MODEL:+--model "$MODEL"}
E=${EMBED:+--embed-model "$EMBED"}
droneops index $E
# 1) Search only (no LLM), every split: how often the right rule is in the top k?
for mode in bm25 dense hybrid; do
  for k in 3 6 10; do
    droneops eval --retrieval-only --split all --mode $mode -k $k $E --out results/retrieval_${mode}_k$k > /dev/null
  done
done
# 2) Pick k on the DEV split only
for k in 3 6 10; do droneops $M eval --split dev --mode hybrid -k $k $E --out results/dev_hybrid_k$k; done
K=${K:-6}
# 3) Held-out TEST split: closed book vs each retrieval mode
droneops $M eval --split test --mode closed --out results/test_closed
for mode in bm25 dense hybrid; do
  droneops $M eval --split test --mode $mode -k $K $E --out results/test_${mode}
done
python scripts/summarize.py
