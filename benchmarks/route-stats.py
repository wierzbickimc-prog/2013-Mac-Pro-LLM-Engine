#!/usr/bin/env python3
"""Expert-usage statistics from route-trace output.

Usage: route-stats.py --train A.bin [B.bin ...] --test C.bin [D.bin ...] [--slots 3328]

Hot sets are chosen from the train traces and scored on the test traces, so the numbers
show what a static placement learned in advance would serve. Prints aggregates only.
"""
import argparse
import struct

import numpy as np

N_LAYER, N_EXPERT = 40, 256


def load(paths):
    counts = np.zeros((N_LAYER, N_EXPERT), np.int64)
    per_tok = {}  # layer -> list of (n_tok, n_used) id arrays
    for p in paths:
        data = open(p, "rb").read()
        off = 0
        while off < len(data):
            layer, n_tok, n_used = struct.unpack_from("<3i", data, off)
            off += 12
            ids = np.frombuffer(data, np.int32, n_tok * n_used, off).reshape(n_tok, n_used)
            off += ids.nbytes
            np.add.at(counts[layer], ids.ravel(), 1)
            per_tok.setdefault(layer, []).append(ids)
    return counts, {k: np.concatenate(v) for k, v in per_tok.items()}


def hot_masks(train, slots):
    """Per-layer uniform (slots/40 each) and global greedy (most-hit experts anywhere)."""
    per = slots // N_LAYER
    uni = np.zeros_like(train, bool)
    for l in range(N_LAYER):
        uni[l, np.argsort(-train[l], kind="stable")[:per]] = True
    glob = np.zeros(train.size, bool)
    glob[np.argsort(-train.ravel(), kind="stable")[:slots]] = True
    return uni, glob.reshape(train.shape)


def score(mask, toks):
    hits = sum(mask[l][ids].sum() for l, ids in toks.items())
    total = sum(ids.size for ids in toks.values())
    # per (layer, token): number of cold experts; zero means the CPU has nothing to do
    # (the last layer computes only output tokens, so layers have different token counts)
    cold = [(~mask[l][toks[l]]).sum(1) for l in sorted(toks)]
    zero = np.mean([(c == 0).mean() for c in cold])
    return hits / total, zero, sum(c.mean() for c in cold), None


ap = argparse.ArgumentParser()
ap.add_argument("--train", nargs="+", required=True)
ap.add_argument("--test", nargs="+", required=True)
ap.add_argument("--slots", type=int, nargs="+", default=[3328])
a = ap.parse_args()

train, _ = load(a.train)
test_counts, test = load(a.test)
n = test_counts.sum(1, keepdims=True)
p = test_counts / np.maximum(n, 1)
ent = -(p * np.log2(np.where(p > 0, p, 1))).sum(1)
print(f"test tokens: {test[0].shape[0]}")
print(f"effective experts per layer (2^entropy, of 256): min {2**ent.min():.0f} median {2**np.median(ent):.0f} max {2**ent.max():.0f}")
for k in (32, 64, 96, 128):
    oracle = np.sort(test_counts, 1)[:, ::-1][:, :k].sum() / test_counts.sum()
    print(f"  oracle top-{k}/layer covers {100 * oracle:.1f}% of test uses")
for slots in a.slots:
    uni, glob = hot_masks(train, slots)
    print(f"slots {slots} ({slots / 256:.1f} layers' worth, {slots * 1.6875 / 1024:.2f} GiB):")
    for name, m in (("per-layer uniform", uni), ("global greedy", glob)):
        cov, zero, cold_per_tok, _ = score(m, test)
        print(f"  {name:18s} coverage {100 * cov:5.1f}%  layer-tokens with no CPU work {100 * zero:5.1f}%  "
              f"CPU expert uses/token {cold_per_tok:6.1f} (of 320)")
