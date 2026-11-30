#!/usr/bin/env bash
# Real-workload MTP check on a private chat prompt (path in PROMPT_JSON). Adopted settings, with and without MTP.
# Prompt and replies stay under data/private; results/ gets only timings, draft stats and reply hashes.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
prompt=${PROMPT_JSON:?set PROMPT_JSON}
series="results/$(date +%Y%m%d_%H%M%S)-real-prompt-mtp"
private="data/private/replies/$(basename "$series")"
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}" GGML_VK_TOPK_MOE_REDUCE=1
server=build/tahiti-dev/bin/llama-server
model=models/Qwen3.6-35B-A3B-Q4_K_M.gguf
mtp=models/mtp-Qwen3.6-35B-A3B-Q4_0.gguf
common=(--threads 8 --threads-batch 8 --batch-size 1024 --ubatch-size 1024 --flash-attn off --load-mode none
  --cache-ram 0 --ctx-checkpoints 0 --device Vulkan0,Vulkan1 --gpu-layers all --split-mode layer --tensor-split 1,1)
ot() { echo "blk\\.(?!($1)\\.)[0-9]+\\.ffn_(gate|up|gate_up|down)_exps=CPU"; }
b15='2|5|7|10|12|14|16|18|22|24|27|29|31|34|36'
b13='5|7|10|12|14|16|22|24|27|29|31|34|36'
run() { python3 benchmarks/chat-bench.py --server "$server" --model "$model" --messages "$prompt" \
  --out "$series/$1" --private "$private" --max-tokens "${MAX_TOKENS:-4096}" --repetitions "${REPETITIONS:-2}" -- "${@:2}"; }
if [[ -n ${ONLY_BASELINES:-} ]]; then
  run nomtp-static15 "${common[@]}" --override-tensor "$(ot "$b15")" --spec-type none
  run nomtp-static13 "${common[@]}" --override-tensor "$(ot "$b13")" --spec-type none
  echo "$series"; exit 0
fi
run nomtp-static15 "${common[@]}" --override-tensor "$(ot "$b15")" --spec-type none
run mtp2-gpu-static13 "${common[@]}" --override-tensor "$(ot "$b13")" --spec-type draft-mtp -md "$mtp" \
  --spec-draft-n-max 2 -devd Vulkan0 -ngld all --spec-draft-n-ubatch 512
run mtp1-gpu-static13 "${common[@]}" --override-tensor "$(ot "$b13")" --spec-type draft-mtp -md "$mtp" \
  --spec-draft-n-max 1 -devd Vulkan0 -ngld all --spec-draft-n-ubatch 512
echo "$series"
