#!/usr/bin/env python3
"""Symbolize and aggregate samples from sampler.c.

Usage: sampler-report.py PREFIX [--tid TID | --busiest] [--top N]
Prints per-thread sample counts, then self and inclusive function counts
for the chosen thread (default: every thread).
"""
import argparse
import bisect
import collections
import struct
import subprocess

MAX_DEPTH = 48
REC = struct.Struct("<ii" + "Q" * MAX_DEPTH)

ap = argparse.ArgumentParser()
ap.add_argument("prefix")
ap.add_argument("--tid", type=int)
ap.add_argument("--busiest", action="store_true", help="only the thread with most samples")
ap.add_argument("--top", type=int, default=40)
ap.add_argument("--skip", type=int, default=2, help="frames to drop (handler + signal trampoline)")
a = ap.parse_args()

maps = []
for line in open(a.prefix + ".maps"):
    parts = line.split()
    if len(parts) < 6 or "x" not in parts[1]:
        continue
    lo, hi = (int(x, 16) for x in parts[0].split("-"))
    maps.append((lo, hi, int(parts[2], 16), parts[5]))
maps.sort()
starts = [m[0] for m in maps]

data = open(a.prefix + ".samples", "rb").read()
samples = []
for off in range(0, len(data) - REC.size + 1, REC.size):
    rec = REC.unpack_from(data, off)
    samples.append((rec[0], rec[2:2 + rec[1]]))

by_tid = collections.Counter(t for t, _ in samples)
print("samples per thread:", by_tid.most_common(12))
tid = a.tid if a.tid is not None else (by_tid.most_common(1)[0][0] if a.busiest else None)
if tid is not None:
    samples = [s for s in samples if s[0] == tid]
    print(f"thread {tid}: {len(samples)} samples")


def locate(pc):
    i = bisect.bisect_right(starts, pc) - 1
    if i < 0 or pc >= maps[i][1]:
        return None
    lo, _, fileoff, path = maps[i]
    return path, pc - lo + fileoff


# symbolize unique (module, offset) pairs with addr2line, one call per module
need = collections.defaultdict(set)
for _, stack in samples:
    for pc in stack[a.skip:]:
        loc = locate(pc - 1)  # return address -> call site
        if loc:
            need[loc[0]].add(loc[1])
names = {}
for path, offs in need.items():
    offs = sorted(offs)
    if not path.startswith("/"):
        continue
    try:
        out = subprocess.run(["addr2line", "-f", "-C", "-e", path] + [hex(o) for o in offs],
                             capture_output=True, text=True, timeout=600).stdout.splitlines()
    except Exception:
        out = []
    base = path.rsplit("/", 1)[-1]
    for i, o in enumerate(offs):
        fn = out[2 * i] if 2 * i < len(out) else "??"
        names[(path, o)] = f"{fn} [{base}]" if fn != "??" else f"?? [{base}+{o:#x}]"

self_c = collections.Counter()
incl_c = collections.Counter()
for _, stack in samples:
    frames = []
    for pc in stack[a.skip:]:
        loc = locate(pc - 1)
        frames.append(names.get(loc, "??") if loc else "??")
    if frames:
        self_c[frames[0]] += 1
    for f in set(frames):
        incl_c[f] += 1
n = max(len(samples), 1)
print(f"\nself (top {a.top}):")
for f, c in self_c.most_common(a.top):
    print(f"{100 * c / n:6.2f}%  {f}")
print(f"\ninclusive (top {a.top}):")
for f, c in incl_c.most_common(a.top):
    print(f"{100 * c / n:6.2f}%  {f}")
