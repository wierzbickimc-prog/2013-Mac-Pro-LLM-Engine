#!/usr/bin/env bash
# Interleaved A/B of environment arms on the dev build (q4-smoke.sh per arm, ROUNDS rounds, order alternates).
#   ARMS="base:GGML_VK_SMALLK=0 new:GGML_VK_SMALLK=512" TAG=smallk bash benchmarks/bench-window.sh bash benchmarks/batch-q4-arms.sh
# Each arm is NAME:VAR=VALUE[,VAR=VALUE...]; the shared defaults below apply to every arm first.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
read -r -a arms <<< "${ARMS:?set ARMS}"
for round in $(seq 1 "${ROUNDS:-2}"); do
  order=("${arms[@]}")
  if (( round % 2 == 0 )); then order=(); for ((i=${#arms[@]}-1; i>=0; i--)); do order+=("${arms[i]}"); done; fi
  for arm in "${order[@]}"; do
    name=${arm%%:*}; settings=${arm#*:}
    echo "## round $round $name ($settings)"
    (
      export GGML_VK_TOPK_MOE_REDUCE=1 GGML_SCHED_EAGER_COPY=3 GGML_VK_DMMV_LARGE_M=600
      export SKIP_STOCK=1 PROMPTS="${PROMPTS:-512 1536}" DECODE="${DECODE:-128}" REPETITIONS="${REPETITIONS:-3}"
      export EXTRA_FLAGS="${EXTRA_FLAGS:---lazy-mode off}"
      IFS=, read -r -a kvs <<< "$settings"
      for kv in "${kvs[@]}"; do [[ -n $kv ]] && export "$kv"; done
      export EXTRA_FLAGS="${EXTRA_FLAGS//@/ }"
      bash benchmarks/q4-smoke.sh | grep -v "^ "
    )
    d=$(ls -d results/*-q4-smoke | tail -1); mv "$d" "${d%-q4-smoke}-q4-${TAG:-arms}-r$round-$name"
  done
done
