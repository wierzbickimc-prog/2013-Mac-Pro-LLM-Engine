#!/usr/bin/env bash
# Re-quantize only the non-expert Q8_0 weights; experts, embeddings and router are copied.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
q=$1   # q6_k or q5_k
src=models/Qwen3.6-35B-A3B-Q4_K_M.gguf
dst=models/Qwen3.6-35B-A3B-Q4_K_M-dense-${q^^}.gguf
nice build/tahiti-dev/bin/llama-quantize --allow-requantize \
  --tensor-type-file "configs/dense-$q.tensor-types" \
  --output-tensor-type q6_k --token-embedding-type q4_k \
  "$src" "$dst" Q4_K_M 14
