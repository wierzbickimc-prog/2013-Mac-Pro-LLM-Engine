#!/usr/bin/env bash
# Step 5 handoff: GGML_SCHED_EAGER_COPY 0 / 1 / 3 at 13 banks, interleaved in rotating order to cancel drift.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-step5-eager-interleaved"
export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS=512 DECODE=128 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}" GGML_VK_TOPK_MOE_REDUCE=1 BATCH=1024 UBATCH=1024
export BANKS='5|7|10|12|14|16|22|24|27|29|31|34|36'
for order in "0 1 3" "3 0 1" "1 3 0"; do
  r=$((${r:-0} + 1))
  for v in $order; do GGML_SCHED_EAGER_COPY=$v bash benchmarks/tahiti-pilot.sh banks "$series/r$r-eager$v" > /dev/null; done
done
python3 benchmarks/summarize.py "$series"/r*
echo "$series"
