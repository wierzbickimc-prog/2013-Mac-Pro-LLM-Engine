#!/usr/bin/env bash
# Long-prompt confirmation of the banks-vs-context edge cells, for LLM mode, run over SSH:
#   bash benchmarks/bench-window.sh bash benchmarks/batch-banks-long.sh
# Fills most of each context (15,000 tokens at 16K, 31,000 at 32K) so the reserved KV cache and
# attention buffers are actually used. Same flags as batch-banks-context.sh; one run per case.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-banks-long"
mkdir -p "$series"
{ echo "llm mode: $(systemctl is-active llm-mode-console.service)"; uptime; } > "$series/conditions.txt"
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}" GGML_VK_TOPK_MOE_REDUCE=1 GGML_SCHED_EAGER_COPY=3

first7='5|7|10|12|14|16|18'
declare -A banks=(
  [b13]='5|7|10|12|14|16|22|24|27|29|31|34|36'
  [b15]="$first7|22|24|27|29|31|34|36|39"
  [b16]="$first7|22|24|27|29|31|34|36|38|39"
)

run() {  # context prompt bank-case
  local out="$series/ctx$(($1 / 1024))k-$3-long"
  echo "== ctx=$1 prompt=$2 $3 $(date +%H:%M:%S)"
  if ! python3 benchmarks/engine.py --server build/tahiti-dev/bin/llama-server \
      --model models/Qwen3.6-35B-A3B-Q4_K_M.gguf \
      --model-sha256 f4ffe03c9139e6a905a5d346f77d9fabdd179367c3280dfd005d1e75ca5ed8c8 \
      --out "$out" --context "$1" --prompts "$2" --decode 128 --warmup-decode 16 --repetitions 1 --timeout 1800 -- \
      --device Vulkan0,Vulkan1 --gpu-layers all --split-mode layer --tensor-split 1,1 \
      --override-tensor "blk\\.(?!(${banks[$3]})\\.)[0-9]+\\.ffn_(gate|up|gate_up|down)_exps=CPU" \
      --flash-attn off --spec-type none --threads 8 --threads-batch 8 --cpu-mask 0x5555 --cpu-strict 1 \
      --batch-size 1024 --ubatch-size 1024 --cache-ram 0 --ctx-checkpoints 0 --load-mode none \
      > "$out.log" 2>&1; then
    echo "   FAILED (see $out.log)"
  fi
}

for b in b13 b15 b16; do run 16384 15000 "$b"; done
for b in b13 b15 b16; do run 32768 31000 "$b"; done

python3 - "$series" <<'EOF'
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
def find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = find(v, key)
            if r is not None:
                return r
    return None
print(f"{'case':18s} {'decode':>7s} {'prefill':>8s} {'first tok s':>11s}  peak VRAM GiB")
for case in sorted(p for p in root.iterdir() if p.is_dir()):
    t = case / "trials.jsonl"
    rows = [json.loads(l) for l in t.open() if '"measurement"' in l] if t.exists() else []
    m = case / "manifest.json"
    vram = find(json.loads(m.read_text()), "peak_bytes") if m.exists() else None
    vram = " / ".join(f"{k[5:]}: {v / 2**30:.2f}" for k, v in sorted(vram.items())) if vram else "-"
    if rows:
        r = rows[0]
        print(f"{case.name:18s} {r['timings']['predicted_per_second']:7.2f} {r['timings']['prompt_per_second']:8.1f} "
              f"{r['first_token_seconds']:11.1f}  {vram}")
    else:
        print(f"{case.name:18s} {'failed':>7s}  {vram}")
EOF
echo "$series"
