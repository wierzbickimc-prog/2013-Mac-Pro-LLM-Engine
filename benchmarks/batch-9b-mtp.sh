#!/usr/bin/env bash
# Qwen3.5-9B Q4_K_M: MTP vs no MTP, launch flags mirroring mfg-local-model (both GPUs, layer split, 16000 ctx).
# Test only: uses this project's build and a separate copy of the model; the service and ~/llama.cpp are untouched.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
series="results/$(date +%Y%m%d_%H%M%S)-9b-mtp"
prod=/home/michael/.cache/huggingface/hub/models--unsloth--Qwen3.5-9B-GGUF/snapshots/3885219b6810b007914f3a7950a8d1b469d598a5/Qwen3.5-9B-Q4_K_M.gguf
mtp=models/9b/Qwen3.5-9B-MTP-Q4_K_M.gguf
prod_sha=03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8
mtp_sha=e8dd94817e95d6c0939102049d068418269978377b13616c4726235e232841fe
export LOAD_MODE=none CONTEXT=16000 PROMPTS="512 1536" DECODE=128 WARMUP_DECODE=16 REPETITIONS=3 THREADS=8
MODEL=$prod MODEL_SHA256=$prod_sha bash benchmarks/tahiti-pilot.sh full "$series/prod-nomtp"
MODEL=$prod MODEL_SHA256=$prod_sha RADV_DEBUG=syncshaders,novm RADV_PERFTEST=aco,gpl \
  bash benchmarks/tahiti-pilot.sh full "$series/prod-nomtp-service-radv-env"
MODEL=$mtp MODEL_SHA256=$mtp_sha bash benchmarks/tahiti-pilot.sh full "$series/mtpfile-nomtp"
for n in 1 2 3; do
  MODEL=$mtp MODEL_SHA256=$mtp_sha SPEC_TYPE=draft-mtp EXTRA_FLAGS="--spec-draft-n-max $n" \
    bash benchmarks/tahiti-pilot.sh full "$series/mtpfile-mtp-n$n" || echo "FAILED mtp n$n"
done
# fallback if the embedded head is not picked up without -md: pass the same file as the draft
MODEL=$mtp MODEL_SHA256=$mtp_sha SPEC_TYPE=draft-mtp EXTRA_FLAGS="-md $mtp --spec-draft-n-max 2" \
  bash benchmarks/tahiti-pilot.sh full "$series/mtpfile-mtp-md-n2" || echo "FAILED mtp md n2"
echo "$series"
