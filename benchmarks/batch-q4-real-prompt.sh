#!/usr/bin/env bash
# Qwen4 real-workload check on a private chat prompt (PROMPT_JSON): best no-MTP placement vs MTP depths.
# Prompt and replies stay under data/private; results/ gets only timings, draft stats and reply hashes.
#   PROMPT_JSON=data/private/paul-ai-concatemer-prompt.json bash benchmarks/bench-window.sh bash benchmarks/batch-q4-real-prompt.sh
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
prompt=${PROMPT_JSON:?set PROMPT_JSON}
series="results/$(date +%Y%m%d_%H%M%S)-q4-real-prompt"
private="data/private/replies/$(basename "$series")"
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}" GGML_VK_TOPK_MOE_REDUCE=1 GGML_SCHED_EAGER_COPY=3 GGML_VK_DMMV_LARGE_M=600
server=build/q4-dev/bin/llama-server
model=${MODEL:-models/qwen4/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf}
mtp=models/qwen4/mtp-Qwen4-35B-A3B-Q4_0.gguf
common=(--threads 8 --threads-batch 8 --cpu-mask 0x5555 --cpu-strict 1 --batch-size 1024 --ubatch-size 1024
  --flash-attn off --load-mode none --lazy-mode off --cache-ram 0 --ctx-checkpoints 0
  --device Vulkan0,Vulkan1 --gpu-layers all --split-mode layer --tensor-split 1,1)
ot() { echo "blk\\.(?!($1)\\.)[0-9]+\\.ffn_(gate|up|gate_up|down)_exps=CPU"; }
b14='2|5|7|10|12|14|16|18|22|24|27|31|34|36'
b11='5|7|10|12|16|22|24|27|31|34|36'
run() { python3 benchmarks/chat-bench.py --server "$server" --model "$model" --messages "$prompt" \
  --out "$series/$1" --private "$private" --max-tokens "${MAX_TOKENS:-2048}" --repetitions "${REPETITIONS:-1}" -- "${@:2}"; }
run nomtp-b14 "${common[@]}" --override-tensor "$(ot "$b14")" --spec-type none
for n in ${MTP_DEPTHS:-1 2 3}; do
  run mtp$n-b14 "${common[@]}" --override-tensor "$(ot "$b14")" --spec-type draft-mtp -md "$mtp" \
    --spec-draft-n-max "$n" -devd "${DRAFT_DEVICE:-Vulkan1}" -ngld all --spec-draft-n-ubatch 512
done
echo "$series"
