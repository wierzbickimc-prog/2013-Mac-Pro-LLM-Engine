#!/usr/bin/env bash
# Banks vs context sweep, for LLM mode (desktop stopped), run over SSH:
#   bash benchmarks/bench-window.sh bash benchmarks/batch-banks-context.sh
# For each context allocation and GPU expert-bank placement: peak VRAM per GPU, decode and prefill.
# Context memory is reserved at server start, so a short prompt shows whether a placement fits.
# Adopted settings, 8 threads pinned one per core, ubatch 1024, no MTP. A failed case is recorded and skipped.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-banks-context"
mkdir -p "$series"
{ echo "llm mode: $(systemctl is-active llm-mode-console.service)"; uptime; } > "$series/conditions.txt"

export SERVER=build/tahiti-dev/bin/llama-server LOAD_MODE=none PROMPTS=512 DECODE=64 WARMUP_DECODE=16 REPETITIONS=1
export GGML_VK_VISIBLE_DEVICES="${GGML_VK_VISIBLE_DEVICES:-1,0}" GGML_VK_TOPK_MOE_REDUCE=1 GGML_SCHED_EAGER_COPY=3
export BATCH=1024 UBATCH=1024 THREADS=8 EXTRA_FLAGS="--cpu-mask 0x5555 --cpu-strict 1"

# layers 0-19 sit on the first logical GPU, 20-39 on the second (split-mode layer, tensor-split 1,1)
first7='5|7|10|12|14|16|18'
declare -A banks=(
  [b13]='5|7|10|12|14|16|22|24|27|29|31|34|36'            # 6 / 7
  [b14]="$first7|22|24|27|29|31|34|36"                     # 7 / 7
  [b15]="$first7|22|24|27|29|31|34|36|39"                  # 7 / 8
  [b16]="$first7|22|24|27|29|31|34|36|38|39"               # 7 / 9
)

for ctx in 4096 8192 16384 32768; do
  for b in b13 b14 b15 b16; do
    out="$series/ctx$((ctx / 1024))k-$b"
    echo "== ctx=$ctx $b $(date +%H:%M:%S)"
    if ! CONTEXT=$ctx BANKS=${banks[$b]} bash benchmarks/tahiti-pilot.sh banks "$out" > "$out.log" 2>&1; then
      echo "   FAILED (see $out.log)"
    fi
  done
done

python3 - "$series" <<'EOF'
import json, pathlib, statistics, sys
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
print(f"{'case':16s} {'decode':>7s} {'prefill':>8s}  peak VRAM GiB by PCI device")
for case in sorted(p for p in root.iterdir() if p.is_dir()):
    rows = []
    t = case / "trials.jsonl"
    if t.exists():
        rows = [json.loads(l) for l in t.open() if '"measurement"' in l]
    vram = None
    m = case / "manifest.json"
    if m.exists():
        vram = find(json.loads(m.read_text()), "peak_bytes")
        if vram:
            vram = " / ".join(f"{k[5:]}: {v / 2**30:.2f}" for k, v in sorted(vram.items()))
    if rows:
        tg = statistics.median(r["timings"]["predicted_per_second"] for r in rows)
        pp = statistics.median(r["timings"]["prompt_per_second"] for r in rows)
        print(f"{case.name:16s} {tg:7.2f} {pp:8.1f}  {vram}")
    else:
        print(f"{case.name:16s} {'failed':>7s} {'':8s}  {vram}")
EOF
echo "$series"
