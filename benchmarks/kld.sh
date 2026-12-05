#!/usr/bin/env bash
# Quality check on wikitext-2 test (first CHUNKS x 512 tokens).
#   kld.sh base   MODEL OUT_DIR             -> writes reference logits + PPL
#   kld.sh compare MODEL OUT_DIR [cpu-moe]  -> KLD vs reference logits
# Placement is static15 unless "cpu-moe" is given (noise-floor run).
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mode=$1 model=$2 out=$3 place=${4:-static15}
mkdir -p "$out"
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}"
banks="${BANKS:-2|5|7|10|12|14|16|18|22|24|27|29|31|34|36}"
if [[ $place == cpu-moe ]]; then
  placement=(--device Vulkan0,Vulkan1 -ngl all --split-mode layer --tensor-split 1,1 --cpu-moe)
else
  placement=(--device Vulkan0,Vulkan1 -ngl all --split-mode layer --tensor-split 1,1
    --override-tensor "blk\\.(?!($banks)\\.)[0-9]+\\.ffn_(gate|up|gate_up|down)_exps=CPU")
fi
logits="${LOGITS:-data/kld-base-logits.bin}"
common=(-m "$model" -f data/wikitext/wikitext-2-raw/wiki.test.raw -c 512 -b 512 -ub 128
  --chunks "${CHUNKS:-32}" -t 8 --flash-attn off --load-mode none "${placement[@]}")
if [[ $mode == base ]]; then
  "${BIN:-build/tahiti-dev/bin/llama-perplexity}" "${common[@]}" --kl-divergence-base "$logits" > "$out/perplexity.log" 2>&1
else
  "${BIN:-build/tahiti-dev/bin/llama-perplexity}" "${common[@]}" --kl-divergence-base "$logits" --kl-divergence \
    > "$out/perplexity.log" 2>&1
fi
sha256sum "$model" | cut -c1-16 > "$out/model.sha256-prefix"
grep -E 'Final estimate|Mean PPL|Mean    KLD|Maximum KLD|99.9%   KLD|99.0%   KLD|Median  KLD|Same top|RMS Δp' "$out/perplexity.log" || tail -5 "$out/perplexity.log"
