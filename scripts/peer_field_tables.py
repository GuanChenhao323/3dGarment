"""Exact finite contrasts averaging over recipients and all six switch orders."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations, permutations

from program_peer_tables import conflict

METRICS = (
    "full_rule",
    "verified",
    "joint",
    "correct",
    "kind",
    "side",
    "t2",
    "own",
    "t1_fail",
    "repair",
    "harm",
    "iou_ppm",
    "f1_ppm",
    "solver_failed",
)
BINARY = ("full_rule", "verified", "joint", "t2")
BITS = (1, 2, 4)


def attribute(x):
    y = Counter()
    for path in permutations(BITS):
        m = 0
        for b in path:
            y[b] += Fraction(x[m | b] - x[m], 6)
            m |= b
    if sum(y.values()) != x[7] - x[0]:
        raise ValueError("Inconsistent decomposition")
    return [y[b] for b in BITS]


def matrix(r, j):
    own = r["scores"]["emitted"]
    if r["rank"] == j:
        return own
    return r["scores"][r["choices"][str(j)][0]]


def fixed(groups):
    out = []
    for k in BINARY:
        c = Counter()
        for g in groups:
            success = [r["scores"]["emitted"][k] for r in g]
            options = [[matrix(r, s["rank"])[k] for r in g] for s in g]
            counts = list(map(sum, options))
            costs = [
                sum(a > b for a, b in zip(success, x, strict=True)) for x in options
            ]
            c["own"] += sum(success)
            c["best"] += max(counts)
            c["worst"] += min(counts)
            c["lost"] += min(costs)
            c["better"] += int(sum(success) > max(counts))
            c["worse"] += int(sum(success) < max(counts))
            c["has_hit"] += int(any(success))
            c["covered"] += int(any(success) and not min(costs))
        out.append({"metric": k, "groups": len(groups), **c})
    return out


def pairs(groups):
    z = Counter()
    for g in groups:
        for a, b in combinations([r for r in g if r["requests"]], 2):
            if not any(conflict(u, b["requests"][k]) for k, u in a["requests"].items()):
                continue
            z["pairs"] += 1
            for m in ("emitted", "procedure"):
                for k in ("kind", "side", "correct"):
                    z[m + "_" + k] += int(
                        all(r["scores"][m][k] == len(r["requests"]) for r in (a, b))
                    )
    if z["pairs"] != 185 or z["emitted_correct"] or z["procedure_correct"]:
        raise ValueError("Different incompatible pairs")
    return [dict(z)]


def aggregate(rows):
    out = [Counter() for _ in range(8)]
    for r in rows:
        paths = list(r["choices"].values()) or [["emitted"] * 8]
        for path in paths:
            if len(path) != 8 or path[-1] != "emitted":
                raise ValueError("Broken switch path")
            for i, key in enumerate(path):
                for m in METRICS:
                    out[i][m] += Fraction(r["scores"][key][m], len(paths))
    return out


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Different designs")
    groups = defaultdict(list)
    for r in rows:
        if r["choices"]:
            groups[r["key"]].append(r)
    g = list(groups.values())
    if len(g) != 39 or sum(map(len, g)) != 184:
        raise ValueError("Different support")
    counts = aggregate(rows)
    partial = [aggregate(group) for group in g]
    effects = []
    for k in METRICS:
        x = [r[k] for r in counts]
        unit = Fraction(1, 500) if k.endswith("_ppm") else 1000000
        y = attribute(x)
        diff = [r[-1][k] - r[0][k] for r in partial]
        if sum(diff) != x[7] - x[0]:
            raise ValueError("Unexplained change")
        effects.append(
            {
                "metric": k,
                "type": round(y[0] * unit),
                "side": round(y[1] * unit),
                "amount": round(y[2] * unit),
                "total": round((x[7] - x[0]) * unit),
                "higher_keys": sum(d > 0 for d in diff),
                "lower_keys": sum(d < 0 for d in diff),
                "leave_one_min": round((sum(diff) - max(diff)) * unit),
                "leave_one_max": round((sum(diff) - min(diff)) * unit),
            }
        )
    scores = [
        {
            "mask": i,
            **{
                k: round(v / 500) if k.endswith("_ppm") else round(v * 1000000)
                for k, v in cnt.items()
            },
        }
        for i, cnt in enumerate(counts)
    ]
    return {
        "peer_field_scores.csv": scores,
        "peer_field_effects.csv": effects,
        "peer_field_constants.csv": fixed(g),
        "peer_field_conflicts.csv": pairs(g),
    }
