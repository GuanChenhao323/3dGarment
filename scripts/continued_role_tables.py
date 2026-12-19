"""Measure role changes within each independent drawing, paired by image."""

import numpy as np
from summarize_visual_mates import interval
from symmetric_tables import METRICS, totals

KEYS = ("C", "G", "E", "P")


def effects(seq):
    z = {
        k: np.array([[s[k][m] for m in METRICS] for s in seq], dtype=np.int64)
        for k in KEYS
    }
    c = z["C"] - z["G"]
    e = z["E"] - z["P"]
    scale = np.array([1e6 if m.endswith("_ppm") else 1 for m in METRICS])
    for name, d in (
        ("C-G", c),
        ("E-P", e),
        ("interaction", c - e),
        ("C-E", z["C"] - z["E"]),
    ):
        for k, v, (avg, lo, hi) in zip(METRICS, d.T, interval(d / scale), strict=True):
            yield {
                "contrast": name,
                "metric": k,
                "higher": int((v > 0).sum()),
                "lower": int((v < 0).sum()),
                "ppm": avg,
                "lo": lo,
                "hi": hi,
            }


def pathways(seq):
    # Cross tabulate changes in all-instruction coverage against changes in verification.
    for a, b in (("C", "G"), ("E", "P")):
        for u in (-1, 0, 1):
            for v in (-1, 0, 1):
                pool = [
                    s
                    for s in seq
                    if s[a]["full_rule"] - s[b]["full_rule"] == u
                    and s[a]["verified"] - s[b]["verified"] == v
                ]
                yield {
                    "method": a,
                    "control": b,
                    "rule_change": u,
                    "verified_change": v,
                    "n": len(pool),
                    "joint_gain": sum(int(s[a]["joint"] > s[b]["joint"]) for s in pool),
                    "joint_loss": sum(int(s[a]["joint"] < s[b]["joint"]) for s in pool),
                }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)) or sum(
        r["unseen"] for r in rows
    ) != 111:
        raise ValueError("Missing cases")
    scores = [r["scores"] for r in rows]
    for s in scores:
        if any(
            s["G"][f] != s["C"][f]
            for f in ("generation_rejected", "matched", "complete")
        ):
            raise ValueError("Changed Geometry")
        for arm in KEYS:
            z = s[arm]
            if (
                z["joint"] != z["verified"] * z["own"] * z["full_rule"]
                or z["verified"] > z["complete"]
            ):
                raise ValueError("Invalid joint")
    return {
        "continued_roles_scores.csv": [
            *totals("all", scores, KEYS),
            *totals("unseen", [r["scores"] for r in rows if r["unseen"]], KEYS),
        ],
        "continued_roles_effects.csv": list(effects(scores)),
        "continued_roles_paths.csv": list(pathways(scores)),
    }
