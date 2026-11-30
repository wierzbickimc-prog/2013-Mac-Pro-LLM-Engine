#!/usr/bin/env bash
# Scheduler split profile A/B: VARIANT_ENV (space separated VAR=VALUE) vs defaults, 13 banks.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-sched-ab-${TAG:-variant}"
export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS=512 DECODE=128 WARMUP_DECODE=16 REPETITIONS=2 THREADS=8
export GGML_VK_TOPK_MOE_REDUCE=1 BATCH=1024 UBATCH=1024 GGML_SCHED_PROFILE=32
export BANKS='5|7|10|12|14|16|22|24|27|29|31|34|36'
bash benchmarks/tahiti-pilot.sh banks "$series/default"
env ${VARIANT_ENV:?} bash benchmarks/tahiti-pilot.sh banks "$series/variant"
for c in default variant; do echo "== $c"; grep sched_profile "$series/$c/server.log" | tail -4; done
echo "$series"
