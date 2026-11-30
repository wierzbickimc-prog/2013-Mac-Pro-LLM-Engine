#!/usr/bin/env bash
# Step 5: elementwise shaders at 512 threads x 1 iteration (patch 0004) vs the pre-change libraries.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-step5-elementwise"
export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS="512 1536" DECODE=128 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
export GGML_VK_TOPK_MOE_REDUCE=1 BATCH=1024 UBATCH=1024
LD_LIBRARY_PATH=$PWD/build/tahiti-dev-pre-elementwise bash benchmarks/tahiti-pilot.sh static15 "$series/before"
bash benchmarks/tahiti-pilot.sh static15 "$series/after"
PROMPTS=512 REPETITIONS=1 DECODE=16 GGML_VK_PERF_LOGGER=1 bash benchmarks/tahiti-pilot.sh static15 "$series/perf-after"
echo "$series"
