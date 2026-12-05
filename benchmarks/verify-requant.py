#!/usr/bin/env python3
"""Compare a re-quantized GGUF against its source, tensor by tensor.

Usage: python3 -I benchmarks/verify-requant.py SOURCE.gguf VARIANT.gguf
Reports type changes by tensor class, checks that every tensor whose type
is unchanged is byte-identical, and prints sizes. Exit 1 on any mismatch.
"""
import collections
import hashlib
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "upstream/llama.cpp-q4/gguf-py"))
from gguf import GGUFReader  # noqa: E402


def tensors(path):
    """All tensors of a GGUF, following -0000N-of-0000M split siblings."""
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", path)
    paths = [f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf" for i in range(1, int(m.group(2)) + 1)] if m else [path]
    return {t.name: t for p in paths for t in GGUFReader(p).tensors}


a, b = (tensors(p) for p in sys.argv[1:3])
ok = set(a) == set(b)
if not ok:
    print("tensor sets differ:", sorted(set(a) ^ set(b))[:10])
changes = collections.Counter()
same_bytes = changed_bytes_a = changed_bytes_b = 0
for name in sorted(a):
    ta, tb = a[name], b.get(name)
    if tb is None:
        continue
    cls = re.sub(r"^blk\.\d+\.", "", name)
    if ta.tensor_type != tb.tensor_type:
        changes[(cls, ta.tensor_type.name, tb.tensor_type.name)] += 1
        changed_bytes_a += ta.n_bytes
        changed_bytes_b += tb.n_bytes
        continue
    if hashlib.sha256(ta.data.tobytes()).digest() != hashlib.sha256(tb.data.tobytes()).digest():
        print("DIFFERENT BYTES with same type:", name)
        ok = False
    same_bytes += ta.n_bytes
for (cls, ta, tb), n in sorted(changes.items()):
    print(f"{cls:32s} {ta:>6s} -> {tb:<6s} x{n}")
print(f"unchanged and byte-identical: {same_bytes / 2**30:.2f} GiB")
print(f"changed: {changed_bytes_a / 2**20:.0f} MiB -> {changed_bytes_b / 2**20:.0f} MiB")
sys.exit(0 if ok else 1)
