#!/usr/bin/env bash
# Flash attention off vs on, dev build, adopted settings, interleaved rounds.
#   bash benchmarks/bench-window.sh bash benchmarks/batch-q4-fa.sh
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export GGML_VK_TOPK_MOE_REDUCE=1 GGML_SCHED_EAGER_COPY=3 GGML_VK_DMMV_LARGE_M=300
export SKIP_STOCK=1 PROMPTS="${PROMPTS:-512 1536}" DECODE=128 REPETITIONS=3
for round in 1 2; do
  if (( round % 2 )); then order="off on"; else order="on off"; fi
  for fa in $order; do
    echo "## round $round fa-$fa"
    FA=$fa EXTRA_FLAGS="--lazy-mode off" bash benchmarks/q4-smoke.sh | grep -v "^ "
    d=$(ls -d results/*-q4-smoke | tail -1); mv "$d" "${d%-q4-smoke}-q4-fa-r$round-$fa"
  done
done
