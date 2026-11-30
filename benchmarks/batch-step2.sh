#!/usr/bin/env bash
# Step 2: dense re-quantization. Speed at identical placement, then extra banks, then quality.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-step2-dense-requant"
base=models/Qwen3.6-35B-A3B-Q4_K_M.gguf
q6=models/Qwen3.6-35B-A3B-Q4_K_M-dense-Q6_K.gguf
q5=models/Qwen3.6-35B-A3B-Q4_K_M-dense-Q5_K.gguf
sha() { sha256sum "$1" | cut -d' ' -f1; }
export LOAD_MODE=none PROMPTS=512 DECODE=128 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
for m in base q6 q5; do
  MODEL=${!m} MODEL_SHA256=$(sha "${!m}") bash benchmarks/tahiti-pilot.sh static15 "$series/speed-static15-$m"
done
# one extra bank per card from freed VRAM (layer 19 on the first card, 39 on the second)
BANKS='2|5|7|10|12|14|16|18|19|22|24|27|29|31|34|36|39' \
  MODEL=$q5 MODEL_SHA256=$(sha "$q5") bash benchmarks/tahiti-pilot.sh banks "$series/speed-static17-q5"
BANKS='2|5|7|10|12|14|16|18|19|22|24|27|29|31|34|36|39' \
  MODEL=$q6 MODEL_SHA256=$(sha "$q6") bash benchmarks/tahiti-pilot.sh banks "$series/speed-static17-q6"
bash benchmarks/kld.sh base    "$base" "$series/kld-base"
bash benchmarks/kld.sh compare "$base" "$series/kld-noise-floor-cpu-moe" cpu-moe
bash benchmarks/kld.sh compare "$q6"   "$series/kld-q6"
bash benchmarks/kld.sh compare "$q5"   "$series/kld-q5"
echo "$series"
