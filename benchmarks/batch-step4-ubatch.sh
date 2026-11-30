#!/usr/bin/env bash
# Step 4: prefill. All offloaded expert ops go to Vulkan0 and re-upload CPU banks every microbatch,
# so a larger microbatch amortizes the upload. static15, TOPK reduce on.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-step4-ubatch"
export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS="1536" DECODE=64 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
export GGML_VK_TOPK_MOE_REDUCE=1
for ub in 128 256 512; do
  UBATCH=$ub bash benchmarks/tahiti-pilot.sh static15 "$series/ub$ub" || echo "FAILED ub$ub"
done
BATCH=1024 UBATCH=1024 bash benchmarks/tahiti-pilot.sh static15 "$series/ub1024" || echo "FAILED ub1024"
echo "$series"
