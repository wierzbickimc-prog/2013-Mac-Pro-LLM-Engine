#!/usr/bin/env bash
# Start the dev server with --no-host and GGML_HUGEPAGES=1, report huge page use once loaded, then stop it.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
banks='2|5|7|10|12|14|16|18|22|24|27|29|31|34|36'
GGML_VK_VISIBLE_DEVICES=1,0 GGML_HUGEPAGES=1 build/tahiti-dev/bin/llama-server -m models/Qwen3.6-35B-A3B-Q4_K_M.gguf \
  --device Vulkan0,Vulkan1 --gpu-layers all --split-mode layer --tensor-split 1,1 \
  --override-tensor "blk\\.(?!($banks)\\.)[0-9]+\\.ffn_(gate|up|gate_up|down)_exps=CPU" \
  --no-host --load-mode none -c 4096 --port 18099 --host 127.0.0.1 > results/check-thp-server.log 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null || true' EXIT
for _ in $(seq 1 300); do
  curl -sf http://127.0.0.1:18099/health >/dev/null 2>&1 && break
  sleep 1
done
grep -E 'Rss|AnonHugePages' /proc/$pid/smaps_rollup
grep -iE 'madvise|hugepage' results/check-thp-server.log || true
grep -E 'thp_fault_alloc|thp_fault_fallback ' /proc/vmstat
