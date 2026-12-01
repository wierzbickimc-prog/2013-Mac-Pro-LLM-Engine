#!/usr/bin/env bash
# Re-quantize the experts of the 27 CPU layers (13-bank placement) to Q3_K; everything else keeps its type.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
v=$1   # q3k-all or q3k-gu
src=${SRC:-models/Qwen3.6-35B-A3B-Q4_K_M.gguf}
dst=${DST:-models/Qwen3.6-35B-A3B-cpu-exps13-$v.gguf}
nice build/tahiti-dev/bin/llama-quantize --allow-requantize ${IMATRIX:+--imatrix "$IMATRIX"} \
  --tensor-type-file "configs/cpu-exps13-$v.tensor-types" \
  --output-tensor-type q8_0 --token-embedding-type q4_k \
  "$src" "$dst" Q4_K_M 14
