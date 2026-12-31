"""Degree profiles with explicit isolated panels and both ends of self seams."""

import hashlib
import json
from collections import Counter, defaultdict
from itertools import islice

import numpy as np


def degrees(layout):
    sizes, links = layout
    degree = dict.fromkeys(sizes, 0)
    seen = set()
    for a, b, _ in links:
        for slot, j in (a, b):
            if not 0 <= j < sizes[slot] or (slot, j) in seen:
                raise ValueError("Invalid occupied index")
            seen.add((slot, j))
            degree[slot] += 1
    return degree


def profile(d):
    return tuple(sorted(d.values()))


def stratum(row):
    if not row or row[0] < 0 or sum(row) % 2:
        raise ValueError("Invalid degree list")
    return len(row), sum(row) // 2


def training(paired, n):
    from audit_stitch_novelty import records
    from predict_stitch_program import digest, read
    from stitch_topology import structure

    from sewable.gen.train import target_of

    path = paired / "program.train.jsonl"
    if digest(path) != read(paired / "paired.json")["train"]["program"]["sha256"]:
        raise ValueError("Changed training inputs")
    ids = set()
    rows = []
    for r in islice(records(path), n):
        if r["split"] != "train":
            raise ValueError("Split mismatch")
        ids.add(r["design_id"])
        rows.append(profile(degrees(structure(json.loads(target_of(r))))))
    if (
        len(ids) != n
        or sum(stratum(q)[1] for q in rows) != {128: 3971, 10000: 301662}[n]
    ):
        raise ValueError("Training drift")
    return rows


def schedules(rows):
    freq = Counter(rows)
    cells = defaultdict(list)
    for i, q in enumerate(rows):
        cells[stratum(q)].append(i)
    rare = np.ones(len(rows), dtype=np.float64)
    shuffled = rare.copy()
    rng = np.random.default_rng(1212)
    for _, ids in sorted(cells.items()):
        counts = np.array([freq[rows[i]] for i in ids], dtype=float)
        raw = 1 / np.sqrt(counts)
        if counts.min() != counts.max():
            rare[ids] = raw / raw.mean()
        shuffled[ids] = rng.permutation(rare[ids])
        if not np.isclose(sum(rare[ids]), len(ids)) or sorted(rare[ids]) != sorted(
            shuffled[ids]
        ):
            raise ValueError("Mass mismatch")
    return {"rare": rare, "permuted": shuffled}


def exposure(rows, weights):
    f = Counter(rows)
    n = len(rows)
    a, b = weights["rare"], weights["permuted"]
    stats = {
        "n": n,
        "strata": len({stratum(r) for r in rows}),
        "profiles": len(f),
        "changed": int(np.sum(a != 1)),
        "different": int(np.sum(a != b)),
        "ess": round(n * n / float(a @ a), 4),
        "min": round(float(a.min()), 6),
        "max": round(float(a.max()), 6),
    }
    cells = []
    counts = np.asarray([f[q] for q in rows])
    for lo, hi in ((1, 1), (2, 5), (6, 20), (21, 10000)):
        mask = (counts >= lo) & (counts <= hi)
        cells.append(
            {
                "lower": lo,
                "upper": hi,
                "n": int(mask.sum()),
                **{k: round(float(v[mask].sum()), 6) for k, v in weights.items()},
            }
        )
    return {
        "stats": stats,
        "cells": cells,
        "hash": hashlib.sha256(a.tobytes() + b.tobytes()).hexdigest(),
    }


def compare(candidate, target):
    u, v = profile(candidate), profile(target)
    x, y = tuple(i for i in u if i), tuple(i for i in v if i)
    a = {p: k for p, k in candidate.items() if k}
    b = {p: k for p, k in target.items() if k}
    return {
        "roster": int(candidate.keys() == target.keys()),
        "slots": int(a.keys() == b.keys()),
        "degree": int(a == b),
        "active": int(len(x) == len(y)),
        "positive": int(x == y),
        "isolated": int(len(u) - len(x) == len(v) - len(y)),
        "panels": int(len(u) == len(v)),
        "stitches": int(sum(u) == sum(v)),
        "both": int(stratum(u) == stratum(v)),
        "profile": int(u == v),
    }
