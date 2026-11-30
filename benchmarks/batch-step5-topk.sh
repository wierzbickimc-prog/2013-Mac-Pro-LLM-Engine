#!/usr/bin/env bash
# TOPK_MOE argmax via subgroup reductions (patches/0002) vs stock shuffle loop, same dev binary.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-step5-topk-moe"
export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS=512 DECODE=128 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
bash benchmarks/tahiti-pilot.sh static15 "$series/stock"
GGML_VK_TOPK_MOE_REDUCE=1 bash benchmarks/tahiti-pilot.sh static15 "$series/reduce"
REPETITIONS=1 DECODE=16 GGML_VK_PERF_LOGGER=1 bash benchmarks/tahiti-pilot.sh static15 "$series/perf-stock"
REPETITIONS=1 DECODE=16 GGML_VK_PERF_LOGGER=1 GGML_VK_TOPK_MOE_REDUCE=1 bash benchmarks/tahiti-pilot.sh static15 "$series/perf-reduce"
echo "$series"
