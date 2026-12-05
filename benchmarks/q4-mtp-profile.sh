#!/usr/bin/env bash
# MTP depth-1 decode profile at 4K and 16K context: verbose load log, scheduler profile, GTT/VRAM samples.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mtp=models/qwen4/mtp-Qwen4-35B-A3B-Q4_0.gguf
export GGML_VK_TOPK_MOE_REDUCE=1 GGML_SCHED_EAGER_COPY=3 GGML_VK_DMMV_LARGE_M=600 GGML_SCHED_PROFILE=${GGML_SCHED_PROFILE:-16}
export SKIP_STOCK=1 PROMPTS=512 DECODE=64 REPETITIONS=1 SPEC_TYPE=${SPEC_TYPE:-draft-mtp}
export BANKS='2|5|7|10|12|14|16|18|22|24|27|31|34|36'
for ctx in ${CTXS:-4096 16384}; do
  ( while true; do echo "$(date +%s.%N) $(cat /sys/class/drm/card*/device/mem_info_gtt_used | tr '\n' ' ') $(cat /sys/class/drm/card*/device/mem_info_vram_used | tr '\n' ' ')"; sleep 0.5; done ) > results/logs/mtp-profile-gtt-$ctx.txt &
  sampler=$!
  if [[ $SPEC_TYPE == none ]]; then extra="--lazy-mode off -lv 4"; else extra="--lazy-mode off -lv 4 -md $mtp -ngld all --spec-draft-n-max 1 --spec-draft-n-ubatch 512 -devd ${DRAFT_DEVICE:-Vulkan1}"; fi
  CONTEXT=$ctx EXTRA_FLAGS="$extra ${MORE_FLAGS:-}" bash benchmarks/q4-smoke.sh | grep -v "^ "
  kill $sampler
  d=$(ls -d results/*-q4-smoke | tail -1); mv "$d" "${d%-q4-smoke}-q4-mtpprof-${TAG:-base}-$ctx"
done
