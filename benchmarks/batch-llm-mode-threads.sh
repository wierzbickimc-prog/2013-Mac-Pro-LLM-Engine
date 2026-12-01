#!/usr/bin/env bash
# Run in LLM mode (desktop stopped), over SSH: probe sweep, then real decode with thread placements, interleaved.
# Usage: bash benchmarks/bench-window.sh bash benchmarks/batch-llm-mode-threads.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-llm-mode-threads"
mkdir -p "$series"
{ echo "llm mode: $(systemctl is-active llm-mode-console.service)"; uptime; } > "$series/conditions.txt"
TYPES=q4_K,q8_0 bash benchmarks/cpu-expert-placement.sh "$series/probe"
export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS=512 DECODE=128 WARMUP_DECODE=16 REPETITIONS=3
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}" GGML_VK_TOPK_MOE_REDUCE=1 GGML_SCHED_EAGER_COPY=3 BATCH=1024 UBATCH=1024
export BANKS='5|7|10|12|14|16|22|24|27|29|31|34|36'
declare -A threads=( [t8]=8 [t8-even]=8 [t12]=12 )
declare -A flags=( [t8]="" [t8-even]="--cpu-mask 0x5555 --cpu-strict 1" [t12]="--cpu-mask 0x3FFC --cpu-strict 1" )
r=0
for order in "t8 t8-even t12" "t12 t8 t8-even" "t8-even t12 t8"; do
  r=$((r + 1))
  for v in $order; do
    THREADS=${threads[$v]} EXTRA_FLAGS=${flags[$v]} bash benchmarks/tahiti-pilot.sh banks "$series/r$r-$v" > /dev/null
  done
done
python3 benchmarks/summarize.py "$series"/r*
echo "$series"
