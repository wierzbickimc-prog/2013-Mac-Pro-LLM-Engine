#!/usr/bin/env bash
# Step 3: where CPU expert weights live. Vulkan pinned host buffer (default) vs plain malloc (--no-host), 4 KiB vs 2 MiB pages.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-step3-hugepages"
export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS=512 DECODE=128 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
export GGML_VK_TOPK_MOE_REDUCE=1
snap() {  # record THP use of the running server once it is loaded
  ( for _ in $(seq 1 240); do
      pid=$(pgrep -f 'tahiti-dev/bin/llama-server' | head -1 || true)
      if [[ -n $pid ]] && (( $(awk '/VmRSS/{print $2}' /proc/$pid/status 2>/dev/null || echo 0) > 10000000 )); then
        grep -E 'AnonHugePages|VmRSS' /proc/$pid/status /proc/$pid/smaps_rollup > "$1" 2>/dev/null; break
      fi
      sleep 1
    done ) &
}
mkdir -p "$series"
snap "$series/pinned.mem";       bash benchmarks/tahiti-pilot.sh static15 "$series/pinned"; wait
snap "$series/nohost-4k.mem";    EXTRA_FLAGS="--no-host" bash benchmarks/tahiti-pilot.sh static15 "$series/nohost-4k"; wait
snap "$series/nohost-thp.mem";   GGML_HUGEPAGES=1 EXTRA_FLAGS="--no-host" bash benchmarks/tahiti-pilot.sh static15 "$series/nohost-thp"; wait
echo "$series"
