#!/usr/bin/env bash
# Wait up to MAX seconds (default 540) for unit q4-NAME to finish; print its log tail.
name=$1; max=${2:-540}; t=0
while systemctl --user is-active --quiet "q4-$name" && (( t < max )); do sleep 10; t=$((t+10)); done
if systemctl --user is-active --quiet "q4-$name"; then echo "STILL RUNNING after ${t}s"; else echo "DONE"; fi
tail -${3:-6} "results/logs/$name.log"
