#!/usr/bin/env bash
# Checkpoint: adopted settings combined (TOPK reduce, ubatch 1024, MTP depth 2) vs the same without MTP.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-combined"
export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS="512 1536" DECODE=128 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
export GGML_VK_TOPK_MOE_REDUCE=1 BATCH=1024 UBATCH=1024
mtp=models/mtp-Qwen3.6-35B-A3B-Q4_0.gguf
b13='5|7|10|12|14|16|22|24|27|29|31|34|36'
bash benchmarks/tahiti-pilot.sh static15 "$series/nomtp-static15"
SPEC_TYPE=draft-mtp BANKS=$b13 EXTRA_FLAGS="-md $mtp --spec-draft-n-max 2 -devd Vulkan0 -ngld all --spec-draft-n-ubatch 512" \
  bash benchmarks/tahiti-pilot.sh banks "$series/mtp2-gpu-static13" || echo "FAILED mtp2-gpu-static13"
SPEC_TYPE=draft-mtp EXTRA_FLAGS="-md $mtp --spec-draft-n-max 2 -devd Vulkan0 -ngld all --cpu-moe-draft --spec-draft-n-ubatch 512" \
  bash benchmarks/tahiti-pilot.sh static15 "$series/mtp2-cpumoe-static15" || echo "FAILED mtp2-cpumoe-static15"
echo "$series"
