"""Paired image comparisons with the frozen reference contour grouping."""

import json
from collections import defaultdict

import numpy as np

SUPPORT = {"all": 500, "unseen": 111, "novel": 42}
COUNTS = (
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
    "valid",
    "complete",
    "matched",
    "over",
    "fixed",
    "harmed",
    "t1_fail",
    "t2",
    "strict",
    "verified",
    "lost",
    "reassigned",
)
EXTRA = (
    "full_rule",
    "self_pass",
    "joint",
    "hits",
    "gather_hits",
    "plain_hits",
    "ease_hits",
)

ARMS = (
    "free_image",
    "free_mode",
    "free_equal",
    "late_image",
    "signal_image",
    "coupled_image",
    "coupled_mode",
    "coupled_equal",
    "mode_image",
)
BINARY = (
    "joint",
    "verified",
    "t2",
    "complete",
    "full_rule",
    "t1_fail",
    "self_pass",
    "valid",
)
CONT = ("iou_ppm", "f1_ppm", "cd_um")
METRICS = (*BINARY, *CONT)
COMPARISONS = [("coupled_image", k) for k in ARMS if k != "coupled_image"] + [
    ("mode_image", "coupled_mode"),
    ("signal_image", "free_image"),
    ("late_image", "free_image"),
    ("free_image", "free_mode"),
]


def summary(g, seq, arm, stage):
    z = [r["scores"][arm][stage] for r in seq]
    n = len(z)
    s = {"group": g, "arm": arm, "stage": stage, "n": n}
    if any(
        v["joint"] != v["verified"] * v["self_pass"] * v["full_rule"]
        or v["peak_um"] > 10000
        or sum(v[k] for k in COUNTS[:4]) != 1
        for v in z
    ):
        raise ValueError("Invalid grade or displacement")
    for k in (*COUNTS, *EXTRA, "self_bad", "exact_joint", "exact_verified"):
        s[k] = sum(v[k] for v in z)
    for k in CONT:
        s[k + "_sum"] = sum(v[k] for v in z)
        s[k] = round(s[k + "_sum"] / n)
    s["exact"] = sum(r["exact"] for r in seq)
    s["peak_um"] = max(v["peak_um"] for v in z)
    s["mean_initial_shift_um"] = round(sum(r["shift"][arm] for r in seq) / n)
    s["max_initial_shift_um"] = max(r["shift"][arm] for r in seq)
    return s


def intervals(g, seq):
    groups = defaultdict(list)
    for i, r in enumerate(seq):
        groups[json.dumps(r["group"])].append(i)
    n = len(groups)
    counts = np.array(list(map(len, groups.values())))
    if n < 2:
        raise ValueError("Too few contours")
    draws = np.random.default_rng(272).multinomial(n, np.full(n, 1 / n), size=10000)
    denom = (draws @ counts)[:, None]
    result = []
    for stage in ("raw", "final"):
        vals = {
            a: np.array(
                [[r["scores"][a][stage][m] for m in METRICS] for r in seq],
                dtype=np.int64,
            )
            for a in ARMS
        }
        for a, b in COMPARISONS:
            d = vals[a] - vals[b]
            d[:, : len(BINARY)] *= 1000000
            by = np.stack([d[v].sum(0) for v in groups.values()])
            lo, hi = np.quantile((draws @ by) / denom, [0.025, 0.975], axis=0)
            for j, k in enumerate(METRICS):
                result.append(
                    {
                        "group": g,
                        "arm": a,
                        "control": b,
                        "stage": stage,
                        "metric": k,
                        "n": len(seq),
                        "clusters": n,
                        "positive": int(sum(d[:, j] > 0)),
                        "negative": int(sum(d[:, j] < 0)),
                        "delta": round(d[:, j].mean()),
                        "lo": round(lo[j]),
                        "hi": round(hi[j]),
                    }
                )
    return result


def gate(a, b, ci):
    return {
        "joint": int(ci["lo"] > 0),
        "verified": int(a["verified"] >= b["verified"]),
        "t2": int(a["t2"] >= b["t2"]),
        "cut": int(a["t1_fail"] <= b["t1_fail"]),
        "valid": int(
            a["valid"] >= b["valid"] and all(a[k] <= b[k] for k in COUNTS[:3])
        ),
        "fidelity": int(
            all(a[k + "_sum"] + 2000 * a["n"] >= b[k + "_sum"] for k in CONT[:2])
        ),
    }


def tables(rows):
    scores = []
    pairs = []
    flags = []
    for group, n in SUPPORT.items():
        sub = [r for r in rows if group == "all" or r[group]]
        if len(sub) != n:
            raise ValueError("Support drift")
        t = {(a, k): summary(group, sub, a, k) for a in ARMS for k in ("raw", "final")}
        scores.extend(t.values())
        pairs.extend(intervals(group, sub))
        if group == "all":
            for b in ("free_image", "coupled_mode", "signal_image", "late_image"):
                [ci] = [
                    p
                    for p in pairs
                    if p["stage"] == "final"
                    and p["arm"] == "coupled_image"
                    and p["control"] == b
                    and p["metric"] == "joint"
                ]
                f = gate(t["coupled_image", "final"], t[b, "final"], ci)
                flags.append({"control": b, **f, "pass": int(all(f.values()))})
    for r in flags:
        r["advance"] = int(all(v["pass"] for v in flags[:2]))
    return {
        "corner_scores.csv": scores,
        "corner_comparisons.csv": pairs,
        "corner_gate.csv": flags,
    }
