#!/usr/bin/env bash
# Qwen4-35B-A3B phase 0: load, op placement and a first timing on stock b12977 and the dev tree.
#   bash benchmarks/bench-window.sh bash benchmarks/q4-smoke.sh
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-q4-smoke"
mkdir -p "$series"
{ echo "llm mode: $(systemctl is-active llm-mode-console.service)"; uptime; } > "$series/conditions.txt"
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}"

model=${MODEL:-models/qwen4/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf}
banks="${BANKS:-5|7|10|12|16|22|24|27|31|34|36}"
read -r -a EXTRA <<< "${EXTRA_FLAGS:-}"

run() {  # name build [extra flags...]
  local name=$1 build=$2; shift 2
  local out="$series/$name"
  echo "== $name $(date +%H:%M:%S)"
  # GTT (GPU-mapped system memory) per card: growth during a run means evicted VRAM
  ( while true; do echo "$(date +%s.%N) $(cat /sys/class/drm/card*/device/mem_info_gtt_used | tr '\n' ' ')"; sleep 0.5; done ) > "$series/$name.gtt" &
  local sampler=$!
  if ! python3 benchmarks/engine.py --server "build/$build/bin/llama-server" \
      --model "$model" --model-sha256 "see models/qwen4/SHA256SUMS" \
      --out "$out" --context "${CONTEXT:-4096}" --prompts ${PROMPTS:-512} --decode "${DECODE:-64}" \
      --warmup-decode 16 --repetitions "${REPETITIONS:-1}" --timeout 1800 -- \
      --device Vulkan0,Vulkan1 --gpu-layers all --split-mode layer --tensor-split 1,1 \
      --override-tensor "blk\\.(?!($banks)\\.)[0-9]+\\.ffn_(gate|up|gate_up|down)_exps=CPU" \
      --spec-type "${SPEC_TYPE:-none}" --threads 8 --threads-batch 8 ${CPU_PIN:---cpu-mask 0x5555 --cpu-strict 1} \
      --batch-size 1024 --ubatch-size 1024 --cache-ram 0 --ctx-checkpoints 0 --load-mode none \
      "$@" > "$out.log" 2>&1; then
    echo "   FAILED (see $out.log)"
  fi
  kill "$sampler" 2>/dev/null
  grep -E "graph splits|CPU_Mapped model buffer|Vulkan[01] model buffer|Vulkan_Host|compute buffer size|fused|lazy" "$out.log" | sort | uniq -c | head -30
}

[[ -n "${SKIP_STOCK:-}" ]] || run stock-fa-off q4     --flash-attn off "${EXTRA[@]}"
run dev-fa-${FA:-off}   q4-dev --flash-attn "${FA:-off}" "${EXTRA[@]}"
