#!/usr/bin/env bash
# Original Q4_K vs hc mixers at Q8_0 (configs/q4-hc-q8_0.tensor-types), interleaved rounds.
#   bash benchmarks/bench-window.sh bash benchmarks/batch-q4-hcq8.sh
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export GGML_VK_TOPK_MOE_REDUCE=1 GGML_SCHED_EAGER_COPY=3 GGML_VK_DMMV_LARGE_M=300
export SKIP_STOCK=1 PROMPTS="512 1536" DECODE=128 REPETITIONS=3
orig=models/qwen4/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf
hcq8=models/qwen4-hcq8/Qwen4-35B-A3B-Q4_K-hcq8-00001-of-00003.gguf
for round in 1 2; do
  if (( round % 2 )); then order="orig hcq8"; else order="hcq8 orig"; fi
  for arm in $order; do
    echo "## round $round $arm"
    if [[ $arm == orig ]]; then MODEL=$orig; else MODEL=$hcq8; fi
    MODEL=$MODEL bash benchmarks/q4-smoke.sh | grep -v "^ "
    d=$(ls -d results/*-q4-smoke | tail -1); mv "$d" "${d%-q4-smoke}-q4-hcq8-r$round-$arm"
  done
done
