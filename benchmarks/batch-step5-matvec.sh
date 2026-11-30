#!/usr/bin/env bash
# Step 5: matvec rows per workgroup (GGML_VK_RM_STDQ=1, GGML_VK_RM_KQ=2) vs defaults, same binary,
# plus the KLD check of the elementwise shader patch against the step 2 reference logits.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-step5-matvec"
export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS="512 1536" DECODE=128 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
export GGML_VK_TOPK_MOE_REDUCE=1 BATCH=1024 UBATCH=1024
export BANKS='5|7|10|12|14|16|22|24|27|29|31|34|36'
bash benchmarks/tahiti-pilot.sh banks "$series/default"
GGML_VK_RM_STDQ=1 GGML_VK_RM_KQ=2 bash benchmarks/tahiti-pilot.sh banks "$series/rm-stdq1-kq2"
PROMPTS=512 REPETITIONS=1 DECODE=16 GGML_VK_PERF_LOGGER=1 GGML_VK_RM_STDQ=1 GGML_VK_RM_KQ=2 \
  bash benchmarks/tahiti-pilot.sh banks "$series/perf-rm-stdq1-kq2"
bash benchmarks/kld.sh compare models/Qwen3.6-35B-A3B-Q4_K_M.gguf "$series/kld-elementwise-topk-vs-step2"
echo "$series"
