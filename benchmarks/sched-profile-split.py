#!/usr/bin/env python3
"""Split GGML_SCHED_PROFILE=1 output into graph kinds by the set of backends used.
Usage: sched-profile-split.py server.log  -> per kind: count, median wall, per-backend compute and copy"""
import re, sys, statistics, collections
blocks, cur = [], None
for l in open(sys.argv[1], errors="replace"):
    m = re.search(r"sched_profile: 1 graphs, wall ([\d.]+) ms", l)
    if m:
        cur = {"wall": float(m.group(1)), "be": {}}; blocks.append(cur); continue
    m = re.search(r"sched_profile:\s+(\S+)\s+splits\s+([\d.]+)/graph\s+copy\s+([\d.]+) ms\s+compute\+sync\s+([\d.]+) ms", l)
    if m and cur is not None:
        cur["be"][m.group(1)] = (float(m.group(2)), float(m.group(3)), float(m.group(4)))
kinds = collections.defaultdict(list)
for b in blocks:
    kinds["+".join(sorted(b["be"]))].append(b)
for k, bs in sorted(kinds.items(), key=lambda x: -len(x[1])):
    print(f"{k:24s} n={len(bs):4d} wall median {statistics.median(b['wall'] for b in bs):7.2f} ms")
    for be in sorted(bs[0]["be"]):
        sp = statistics.median(b["be"][be][0] for b in bs if be in b["be"])
        cp = statistics.median(b["be"][be][1] for b in bs if be in b["be"])
        cc = statistics.median(b["be"][be][2] for b in bs if be in b["be"])
        print(f"    {be:8s} splits {sp:5.1f} copy {cp:6.2f} ms compute+sync {cc:6.2f} ms")
