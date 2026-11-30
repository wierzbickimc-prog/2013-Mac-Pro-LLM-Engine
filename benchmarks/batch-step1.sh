#!/usr/bin/env bash
# Step 1 end-to-end: thread placement and a per-op GPU profile, static15 placement.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-${TAG:-step1-before}"
export LOAD_MODE=none PROMPTS=512 DECODE=128 WARMUP_DECODE=16 REPETITIONS=3
THREADS=8  EXTRA_FLAGS=""                             bash benchmarks/tahiti-pilot.sh static15 "$series/t8-unpinned"
THREADS=8  EXTRA_FLAGS="--cpu-mask 0xFFFE --cpu-strict 1" bash benchmarks/tahiti-pilot.sh static15 "$series/t8-off-cpu0"
THREADS=14 EXTRA_FLAGS="--cpu-mask 0xFFFC --cpu-strict 1" bash benchmarks/tahiti-pilot.sh static15 "$series/t14-cpu2-15"
REPETITIONS=1 DECODE=16 SERVER=build/tahiti-dev/bin/llama-server GGML_VK_PERF_LOGGER=1 THREADS=8 EXTRA_FLAGS="--cpu-mask 0xFFFE --cpu-strict 1" \
  bash benchmarks/tahiti-pilot.sh static15 "$series/perf-logger"
echo "$series"
