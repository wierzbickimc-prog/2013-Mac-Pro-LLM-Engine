#!/usr/bin/env python3
"""Summarize engine.py result directories: q4-summary.py DIR [DIR ...]

Per directory and prompt length: median decode and prefill tok/s, median first
token, the number of measurement trials, distinct greedy outputs, and peak VRAM.
"""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

print(f"{'case':44s} {'prompt':>6s} {'decode':>7s} {'range':>13s} {'prefill':>8s} {'ttft s':>7s} {'n':>2s} {'outs':>4s}  peak VRAM GiB  GTT growth MiB")
for d in map(Path, sys.argv[1:]):
    runs = [p for p in d.rglob("trials.jsonl")]
    for trials in runs:
        rows = defaultdict(list)
        for line in trials.open():
            t = json.loads(line)
            if t.get("kind") != "measurement":
                continue
            rows[t["timings"]["prompt_n"]].append(t)
        vram = ""
        manifest = trials.parent / "manifest.json"
        if manifest.exists():
            v = json.loads(manifest.read_text()).get("vram") or {}
            peaks = v.get("peak_bytes") or {}
            if isinstance(peaks, dict):
                vram = " / ".join(f"{x / 2**30:.2f}" for _, x in sorted(peaks.items()) if isinstance(x, (int, float)))
        gtt = ""
        gfile = trials.parent.parent / (trials.parent.name + ".gtt")
        if gfile.exists():
            rows_g = [list(map(float, l.split()[1:])) for l in gfile.read_text().splitlines() if len(l.split()) > 2]
            if rows_g:
                gtt = " / ".join(f"{(max(c) - c[0]) / 2**20:.0f}" for c in zip(*rows_g))
        name = str(trials.parent.relative_to(d.parent))
        for n, ts in sorted(rows.items()):
            dec = [t["timings"]["predicted_per_second"] for t in ts]
            pre = statistics.median(t["timings"]["prompt_per_second"] for t in ts)
            ttft = statistics.median(t["first_token_seconds"] for t in ts)
            outs = len({t["output_sha256"] for t in ts})
            print(f"{name[-44:]:44s} {n:6d} {statistics.median(dec):7.2f} {min(dec):6.2f}-{max(dec):6.2f} {pre:8.1f} {ttft:7.2f} {len(ts):2d} {outs:4d}  {vram}  {gtt}")
