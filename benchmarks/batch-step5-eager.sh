#!/usr/bin/env bash
# Step 5 handoff: GGML_SCHED_EAGER_COPY 0 / 1 / 3 at 13 banks. Throughput without the split profile,
# then one profiled run per variant, then greedy reply hashes on a public prompt.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-step5-eager"
export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS=512 DECODE=128 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}" GGML_VK_TOPK_MOE_REDUCE=1 BATCH=1024 UBATCH=1024
export BANKS='5|7|10|12|14|16|22|24|27|29|31|34|36'
for v in 0 1 3; do GGML_SCHED_EAGER_COPY=$v bash benchmarks/tahiti-pilot.sh banks "$series/eager$v"; done
for v in 0 1 3; do GGML_SCHED_EAGER_COPY=$v GGML_SCHED_PROFILE=32 REPETITIONS=1 bash benchmarks/tahiti-pilot.sh banks "$series/prof-eager$v"; done
printf '{"messages":[{"role":"user","content":"Explain in detail how a mixture-of-experts transformer routes tokens to experts, with a worked numeric example."}]}\n' > "$series/public-prompt.json"
ot="blk\\.(?!(${BANKS})\\.)[0-9]+\\.ffn_(gate|up|gate_up|down)_exps=CPU"
for v in 0 1 3; do
  GGML_SCHED_EAGER_COPY=$v python3 benchmarks/chat-bench.py --server "$SERVER" --model models/Qwen3.6-35B-A3B-Q4_K_M.gguf \
    --messages "$series/public-prompt.json" --out "$series/chat-eager$v" --private "$series/chat-replies" --max-tokens 768 --repetitions 1 --context 4096 -- \
    --threads 8 --threads-batch 8 --batch-size 1024 --ubatch-size 1024 --flash-attn off --load-mode none --cache-ram 0 --ctx-checkpoints 0 \
    --device Vulkan0,Vulkan1 --gpu-layers all --split-mode layer --tensor-split 1,1 --override-tensor "$ot" --spec-type none
done
python3 benchmarks/summarize.py "$series"/eager* || true
for v in 0 1 3; do echo "== prof eager$v"; grep sched_profile "$series/prof-eager$v/server.log" | tail -4; done
for v in 0 1 3; do echo "== chat eager$v"; python3 -c "import json,sys; t=[json.loads(l) for l in open(sys.argv[1])][0]; print(t['reply_sha256'][:16], round(t['timings']['predicted_per_second'],2), 'tok/s')" "$series/chat-eager$v/trials.jsonl"; done
echo "$series"
