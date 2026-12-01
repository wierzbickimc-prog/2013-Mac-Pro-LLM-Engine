#!/usr/bin/env bash
# CPU expert matmul speed per format and thread placement (siblings are CPU pairs 0+1, 2+3, ...).
# Waits until no rsync runs, so background transfers do not skew the numbers.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
out=${1:?output dir}
mkdir -p "$out"
while pgrep -x rsync > /dev/null; do sleep 10; done
types=${TYPES:-q4_K,q4_0,iq4_nl,q6_K,q8_0}
for rep in 1 2; do
  for run in "unpinned::8" "odd-one-per-core:1,3,5,7,9,11,13,15:8" "even-one-per-core:0,2,4,6,8,10,12,14:8" \
             "cpus-2-13:2-13:12" "cpus-2-15:2-15:14" "unpinned::16"; do
    IFS=: read -r name mask th <<< "$run"
    pre=(); [[ -n $mask ]] && pre=(taskset -c "$mask")
    echo "== rep$rep $name threads=$th load=$(cut -d' ' -f1 /proc/loadavg)"
    PROBE_EXPERT_TYPES=$types "${pre[@]}" build/tahiti-dev/bin/matvec-probe CPU "$th" 0 16 2> /dev/null \
      | awk -F, '/experts/ {printf "  %-30s %6.1f GB/s\n", $2, $6}'
  done
done | tee "$out/placement-clean.txt"
