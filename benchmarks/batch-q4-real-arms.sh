#!/usr/bin/env bash
# Qwen4 real-prompt paired arms (PROMPT_JSON), interleaved rounds with alternating order.
# Prompt and replies stay under data/private; results/ gets only timings, draft stats, VRAM/GTT peaks and reply hashes.
#   PROMPT_JSON=... bash benchmarks/bench-window.sh bash benchmarks/batch-q4-real-arms.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
prompt=${PROMPT_JSON:?set PROMPT_JSON}
series="results/$(date +%Y%m%d_%H%M%S)-q4-real-arms"
private="data/private/replies/$(basename "$series")"
mkdir -p "$series"
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}" GGML_VK_TOPK_MOE_REDUCE=1 GGML_SCHED_EAGER_COPY=3 GGML_VK_DMMV_LARGE_M=600
server=build/q4-dev/bin/llama-server
model=models/qwen4/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf
mtp=models/qwen4/mtp-Qwen4-35B-A3B-Q4_0.gguf
b14='2|5|7|10|12|14|16|18|22|24|27|31|34|36'
common=(--threads 8 --threads-batch 8 --cpu-mask 0x5555 --cpu-strict 1 --flash-attn off --load-mode none --lazy-mode off
  --cache-ram 0 --ctx-checkpoints 0 --device Vulkan0,Vulkan1 --gpu-layers all --split-mode layer --tensor-split 1,1
  --override-tensor "blk\\.(?!($b14)\\.)[0-9]+\\.ffn_(gate|up|gate_up|down)_exps=CPU")
draft=(--spec-type draft-mtp -md "$mtp" -devd Vulkan1 -ngld all --spec-draft-n-ubatch 128)
arm() {
  case $1 in
    none)       echo --batch-size 1024 --ubatch-size 1024 --spec-type none ;;
    fixA-d1)    echo --batch-size 1024 --ubatch-size 1024 "${draft[@]}" --spec-draft-n-max 1 --cpu-moe-draft ;;
    fixB-d1)    echo --batch-size 512 --ubatch-size 512 "${draft[@]}" --spec-draft-n-max 1 ;;
    fixB-d2)    echo --batch-size 512 --ubatch-size 512 "${draft[@]}" --spec-draft-n-max 2 ;;
  esac
}
read -r -a arms <<< "${ARMS:-none fixB-d1 fixB-d2 fixA-d1}"
for round in $(seq 1 "${ROUNDS:-2}"); do
  order=("${arms[@]}")
  if (( round % 2 == 0 )); then order=(); for ((i=${#arms[@]}-1; i>=0; i--)); do order+=("${arms[i]}"); done; fi
  for a in "${order[@]}"; do
    echo "## round $round $a $(date +%H:%M:%S)"
    out="$series/r$round-$a"
    ( while true; do echo "$(date +%s.%N) $(cat /sys/class/drm/card*/device/mem_info_gtt_used | tr '\n' ' ')"; sleep 0.5; done ) > "$out.gtt" &
    sampler=$!
    read -r -a flags <<< "$(arm "$a")"
    python3 benchmarks/chat-bench.py --server "$server" --model "$model" --messages "$prompt" --out "$out" \
      --private "$private/r$round-$a" --max-tokens "${MAX_TOKENS:-2048}" --repetitions 1 -- "${common[@]}" "${flags[@]}" || echo "   FAILED $a"
    kill $sampler
  done
done
echo "$series"
