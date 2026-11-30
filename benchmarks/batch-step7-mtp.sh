#!/usr/bin/env bash
# MTP (native Qwen3.6 next-token head, ggml-org sidecar) vs the same-protocol non-MTP baseline.
# Main model: original Q4_K_M. Greedy, 512-token prompts, 128 decoded tokens, 3 repetitions.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-step7-mtp"
export LOAD_MODE=none PROMPTS=512 DECODE=128 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
mtp=models/mtp-Qwen3.6-35B-A3B-Q4_0.gguf
# static13 frees two banks on the first card to make room for the ~1 GiB draft layer
b13='5|7|10|12|14|16|22|24|27|29|31|34|36'
bash benchmarks/tahiti-pilot.sh static15 "$series/base-static15"
BANKS=$b13 bash benchmarks/tahiti-pilot.sh banks "$series/base-static13"
for n in 1 2 3; do
  SPEC_TYPE=draft-mtp BANKS=$b13 EXTRA_FLAGS="-md $mtp --spec-draft-n-max $n -devd Vulkan0 -ngld all" \
    bash benchmarks/tahiti-pilot.sh banks "$series/mtp-q4_0-gpu-static13-n$n"
done
# draft experts on CPU, main keeps 15 banks
SPEC_TYPE=draft-mtp EXTRA_FLAGS="-md $mtp --spec-draft-n-max 2 -devd Vulkan0 -ngld all --cpu-moe-draft" \
  bash benchmarks/tahiti-pilot.sh static15 "$series/mtp-q4_0-cpumoe-static15-n2"
echo "$series"
