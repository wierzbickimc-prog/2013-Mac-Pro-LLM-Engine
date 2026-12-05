#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
# Defaults reproduce the Qwen3.6 study build. Qwen4 uses
# REVISION=1579b02545274244eb159d204218d8dfab37baf0 (tag b12977, v1.1.1)
# SOURCE_DIR=upstream/llama.cpp-q4 BUILD_DIR=build/q4.
revision=${REVISION:-3e23348afe000eb584a1536f2ee07edb01b01a26}
source_dir=${SOURCE_DIR:-upstream/llama.cpp}
build_dir=${BUILD_DIR:-build/tahiti}
targets=${TARGETS:-llama-server llama-bench}

if [[ ! -d "$source_dir/.git" ]]; then
  git init --quiet "$source_dir"
fi
if ! git -C "$source_dir" cat-file -e "$revision^{commit}" 2>/dev/null; then
  git -C "$source_dir" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git "$revision"
fi
if [[ -n "$(git -C "$source_dir" status --porcelain)" ]]; then
  printf 'The upstream checkout has local changes: %s\n' "$source_dir" >&2
  exit 1
fi
git -C "$source_dir" switch --detach "$revision"

cmake -S "$source_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=${BUILD_TESTS:-OFF} -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_OPENSSL=OFF
cmake --build "$build_dir" --target $targets -j "${JOBS:-8}"
