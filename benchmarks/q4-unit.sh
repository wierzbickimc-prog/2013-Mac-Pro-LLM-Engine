#!/usr/bin/env bash
# Run a benchmark command as its own systemd --user unit (survives the calling session), with the 9B service paused.
#   bash benchmarks/q4-unit.sh NAME VAR=VALUE... -- COMMAND...
#   then: systemctl --user is-active q4-NAME; log in results/logs/NAME.log
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
name=$1; shift
envs=()
while [[ $# -gt 0 && $1 != -- ]]; do envs+=(--setenv="$1"); shift; done
shift
systemd-run --user --unit="q4-$name" --collect --working-directory="$PWD" "${envs[@]}" \
  bash -c 'bash benchmarks/bench-window.sh "$@" > "results/logs/'"$name"'.log" 2>&1' _ "$@"
