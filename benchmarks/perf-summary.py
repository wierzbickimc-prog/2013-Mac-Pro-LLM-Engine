#!/usr/bin/env python3
"""Aggregate GGML_VK_PERF_LOGGER blocks of the decode phase: perf-summary.py server.log TOKENS"""
import re, sys, collections
lines = open(sys.argv[1], errors="replace").read().splitlines()
tokens = int(sys.argv[2])
blocks, cur = [], None
for l in lines:
    if l.startswith("Vulkan Timings:"):
        cur = []
        blocks.append(cur)
    elif cur is not None:
        m = re.match(r"(.+?): (\d+) x ([\d.]+) us = ([\d.]+) us", l)
        if m:
            cur.append((m.group(1), int(m.group(2)), float(m.group(4))))
        elif l.startswith("Total time"):
            cur = None
last_prompt = max(i for i, b in enumerate(blocks) if any(re.search(r" n=(\d+)", op) and int(re.search(r" n=(\d+)", op).group(1)) > 16 for op, _, _ in b))
dec = blocks[last_prompt + 1:]
ops, cnt = collections.Counter(), collections.Counter()
for b in dec:
    for name, n, us in b:
        key = re.sub(r" \(.*", "", name)
        ops[key] += us
        cnt[key] += n
total = sum(ops.values())
print(f"decode blocks={len(dec)} blocks/token={len(dec)/tokens:.1f} gpu_ms/token={total/1000/tokens:.2f} "
      f"dispatches/token={sum(cnt.values())/tokens:.0f}")
for k, v in ops.most_common(25):
    print(f"{v/1000/tokens:7.3f} ms/tok {cnt[k]/tokens:6.1f}/tok {v/cnt[k]:8.1f} us  {k}")
