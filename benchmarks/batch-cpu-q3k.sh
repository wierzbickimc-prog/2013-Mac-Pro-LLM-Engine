#!/usr/bin/env bash
# CPU-layer experts at Q3_K vs the Q4_K_M base, 13 banks, adopted settings. Interleaved speed, then KLD.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-cpu-q3k"
export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS=512 DECODE=128 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}" GGML_VK_TOPK_MOE_REDUCE=1 GGML_SCHED_EAGER_COPY=3 BATCH=1024 UBATCH=1024
export BANKS='5|7|10|12|14|16|22|24|27|29|31|34|36'
declare -A model=( [base]=models/Qwen3.6-35B-A3B-Q4_K_M.gguf
  [q3k-all]=models/Qwen3.6-35B-A3B-cpu-exps13-q3k-all.gguf [q3k-gu]=models/Qwen3.6-35B-A3B-cpu-exps13-q3k-gu.gguf )
declare -A sha
for k in "${!model[@]}"; do sha[$k]=$(sha256sum "${model[$k]}" | cut -d' ' -f1); done
r=0
for order in "base q3k-all q3k-gu" "q3k-gu base q3k-all" "q3k-all q3k-gu base"; do
  r=$((r + 1))
  for v in $order; do
    MODEL=${model[$v]} MODEL_SHA256=${sha[$v]} bash benchmarks/tahiti-pilot.sh banks "$series/r$r-$v" > /dev/null
  done
done
python3 benchmarks/summarize.py "$series"/r*
for v in q3k-all q3k-gu; do echo "== kld $v"; bash benchmarks/kld.sh compare "${model[$v]}" "$series/kld-$v"; done
echo "$series"
