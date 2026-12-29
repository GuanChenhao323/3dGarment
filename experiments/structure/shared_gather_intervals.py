"""Test exact shared targets and finite edits on private gather witnesses."""

import math
import random
from fractions import Fraction

PERM = 200


def interval(r, length):
    a, b = Fraction(str(r)), Fraction(str(length))
    if a <= 0 or b <= 0:
        raise ValueError("Nonpositive gather or receiver")
    return max(Fraction(11, 10), a - 3 * a / b), min(Fraction(3), a + 3 * a / b)


def minimum(bounds):
    if any(lo > hi for lo, hi in bounds):
        return None
    points = []
    for lo, hi in sorted(bounds, key=lambda z: z[1]):
        if not points or points[-1] < lo:
            points.append(hi)
    if any(not any(lo <= x <= hi for x in points) for lo, hi in bounds):
        raise ValueError("Uncovered")
    return points


def groups(values):
    index = {}
    for j, key in enumerate(values):
        index.setdefault(key, []).append(j)
    return list(index.values())


def signs(a, b):
    if a > 3 and b > 3:
        return 1
    return -int(a < -3 and b < -3)


def combine(bounds, ids):
    return max(bounds[i][0] for i in ids), min(bounds[i][1] for i in ids)


def validate(x, r, length):
    if not 1.1 - 1e-10 <= x <= 3 + 1e-10 or abs(x - r) * length / r > 3 + 1e-8:
        raise ValueError("Invalid witness")


def fit(partition, states, lengths):
    total = 0
    for ids in partition:
        ratios, bounds, _ = states[0]
        lo, hi = combine(bounds, ids)
        if lo <= hi:
            total += 1
            for j in ids:
                validate(float((lo + hi) / 2), ratios[j], lengths[j])
    return {
        "groups": len(partition),
        "feasible": total,
        "pass": int(total == len(partition)),
    }


def edits(ids, states, lengths):
    leader = max(ids, key=lengths.__getitem__)
    lo, hi = combine(states[0][1], ids)
    base = lo <= hi
    bad = []
    for k, (ratios, bounds, scales) in enumerate(states[1:], 1):
        a, b = combine(bounds, ids)
        if a > b:
            bad.append(k)
        else:
            for j in ids:
                validate(float((a + b) / 2), ratios[j], lengths[j])
        scale = Fraction(str(scales[leader]))
        lo = max(lo, a / scale)
        hi = min(hi, b / scale)
    witness = None
    if lo <= hi:
        witness = float((lo + hi) / 2)
        for ratios, _, scales in states:
            for j in ids:
                validate(witness * scales[leader], ratios[j], lengths[j])
    return {
        "ids": ids,
        "leader": leader,
        "baseline": int(base),
        "bad_edits": bad,
        "witness": witness,
    }


def score(i, seams, raw, columns):
    n = len(seams)
    lengths = [s["length"] for s in seams]

    def state(ratios, scales):
        return (
            ratios,
            [interval(r, v) for r, v in zip(ratios, lengths, strict=True)],
            scales,
        )

    states = [state([s["ratio"] for s in seams], [1] * n)]
    for steps, rows in columns.values():
        for step, row in zip(steps, rows, strict=True):
            scales = [math.exp(z * step / v) for z, v in zip(row, lengths, strict=True)]
            states.append(
                state([a * b for a, b in zip(raw, scales, strict=True)], scales)
            )
    labels = [
        tuple(signs(a[j], b[j]) for _, (a, b) in columns.values()) for j in range(n)
    ]
    tied = groups([x if any(x) else ("single", j) for j, x in enumerate(labels)])
    partitions = {
        "response": tied,
        "bundle": groups([s["bundle"] for s in seams]),
        "call": groups([s["call"] for s in seams]),
        "single": [list(range(n))],
    }
    metrics = {k: fit(p, states, lengths) for k, p in partitions.items()}
    records = [edits(ids, states, lengths) for ids in tied]
    rng = random.Random(265000 + i)
    ids = list(range(n))
    hits = 0
    for _ in range(PERM):
        rng.shuffle(ids)
        ranges = (combine(states[0][1], [ids[j] for j in block]) for block in tied)
        if all(a <= b for a, b in ranges):
            hits += 1
    pts = minimum(states[0][1])
    complete = int(all(map(any, labels)))
    stable = int(all(r["witness"] is not None for r in records))
    summary = {
        "seams": n,
        "respond": sum(map(any, labels)),
        "complete": complete,
        "edits": len(states) - 1,
        "multiple": int(
            any(
                len({seams[j]["bundle"] for j, x in enumerate(labels) if x[k]}) >= 2
                for k in range(len(columns))
            )
        ),
        "cross_bundle": sum(len({seams[j]["bundle"] for j in g}) > 1 for g in tied),
        "cross_call": sum(len({seams[j]["call"] for j in g}) > 1 for g in tied),
        "random_hits": hits,
        "range_failure": int(pts is None),
        "minimum_sum": len(pts or []),
        "fresh": int(all(not r["bad_edits"] for r in records)),
        "joint": int(all(r["baseline"] and not r["bad_edits"] for r in records)),
        "shared": stable,
        "fewer": int(len(tied) < len(partitions["bundle"])),
        "advance": int(complete and stable and len(tied) < len(partitions["bundle"])),
    }
    if pts is not None:
        for j, (a, b) in enumerate(states[0][1]):
            validate(
                float(next(v for v in pts if a <= v <= b)),
                seams[j]["ratio"],
                lengths[j],
            )
    return {
        "metrics": metrics,
        "groups": records,
        "stats": summary,
        "points": list(map(str, pts or [])),
    }
