#!/usr/bin/env python3
"""Median prefill/decode per case directory: summarize.py DIR [DIR...]"""
import json, statistics, sys, pathlib
for root in sys.argv[1:]:
    for trials in sorted(pathlib.Path(root).glob("**/trials.jsonl")):
        rows = [json.loads(l) for l in trials.open() if '"measurement"' in l]
        if not rows:
            continue
        pp = [r["timings"]["prompt_per_second"] for r in rows]
        tg = [r["timings"]["predicted_per_second"] for r in rows]
        print(f"{str(trials.parent):70s} n={len(rows)} prefill={statistics.median(pp):6.1f} "
              f"decode={statistics.median(tg):5.2f} (min {min(tg):5.2f} max {max(tg):5.2f})")
