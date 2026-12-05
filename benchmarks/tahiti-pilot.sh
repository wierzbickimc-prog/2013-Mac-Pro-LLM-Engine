#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  printf 'Usage: bash benchmarks/tahiti-pilot.sh CASE OUTPUT_DIRECTORY\n' >&2
  exit 2
fi
output=$(realpath -m -- "$2")
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}"

placement=(--device Vulkan0,Vulkan1 --gpu-layers all --split-mode layer --tensor-split 1,1 --cpu-moe)
single=(--device Vulkan0 --gpu-layers all --split-mode none --cpu-moe)
cache=()
ubatch=128
case "$1" in
  cpu) placement=(--device none --gpu-layers 0) ;;
  single) placement=("${single[@]}") ;;
  single-cache2)
    placement=("${single[@]}")
    cache=(--moe-cache-mib 2048 --moe-cache-cpu-share 0.95)
    ;;
  dual) ;;
  full) placement=(--device Vulkan0,Vulkan1 --gpu-layers all --split-mode layer --tensor-split 1,1) ;;
  ub64) ubatch=64 ;;
  ub256) ubatch=256 ;;
  cache2-cpu) cache=(--moe-cache-mib 2048 --moe-cache-cpu-share 0.95) ;;
  cache4-cpu) cache=(--moe-cache-mib 4096 --moe-cache-cpu-share 0.95) ;;
  cache2-upload) cache=(--moe-cache-mib 2048 --moe-cache-cpu-share 0.0) ;;
  static8|static14|static15|banks)
    case "$1" in
      banks) banks="${BANKS:?set BANKS to a regex alternation of layer ids}" ;;
      static8) banks='5|10|14|18|22|27|31|36' ;;
      static14) banks='2|5|7|10|12|14|16|18|22|24|27|29|31|34' ;;
      static15) banks='2|5|7|10|12|14|16|18|22|24|27|29|31|34|36' ;;
    esac
    placement=(--device Vulkan0,Vulkan1 --gpu-layers all --split-mode layer --tensor-split 1,1
      --override-tensor "blk\\.(?!($banks)\\.)[0-9]+\\.ffn_(gate|up|gate_up|down)_exps=CPU")
    ;;
  *) printf 'Unknown case: %s\n' "$1" >&2; exit 2 ;;
esac

cpu_threads="${THREADS:-8}"
read -r -a prompts <<< "${PROMPTS:-512 1536}"
read -r -a extra <<< "${EXTRA_FLAGS:-}"
python3 benchmarks/engine.py --server "${SERVER:-build/tahiti/bin/llama-server}" \
  --model "${MODEL:-models/Qwen3.6-35B-A3B-Q4_K_M.gguf}" \
  --model-sha256 "${MODEL_SHA256:-f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8}" \
  --out "$output" --context "${CONTEXT:-4096}" --prompts "${prompts[@]}" --decode "${DECODE:-48}" \
  --warmup-decode "${WARMUP_DECODE:-24}" --repetitions "${REPETITIONS:-2}" -- \
  "${placement[@]}" "${cache[@]}" --flash-attn "${FLASH_ATTN:-off}" --spec-type "${SPEC_TYPE:-none}" \
  --threads "$cpu_threads" --threads-batch "$cpu_threads" \
  --batch-size "${BATCH:-512}" --ubatch-size "${UBATCH:-$ubatch}" --cache-ram 0 --ctx-checkpoints 0 \
  --load-mode "${LOAD_MODE:-mmap}" "${extra[@]}"
