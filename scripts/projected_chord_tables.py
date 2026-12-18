"""Paired comparisons across all development designs, with nested diagnostics."""

import numpy as np
from cluster_plan_rules import cluster
from grade_redraw import FAIL, METRICS
from panel_chord_transfer import METHODS
from summarize_visual_mates import interval

STATUS = (*FAIL, "relation_rejected", "solver_failed")
N = {
    "all": 500,
    "exposed": 316,
    "identical": 140,
    "identical_miss": 49,
    "graph_gain": 17,
    "gain_miss": 13,
    "unseen": 111,
    "novel": 42,
}
COMPARE = (
    "complete",
    "t2",
    "verified",
    "joint",
    "t1_fail",
    "self_pass",
    "iou_ppm",
    "f1_ppm",
)


def gate(z, n):
    a = z["aligned"]
    b = z["original"]
    t = {
        "wins": int(a["verified"] > max(b["verified"], z["shift"]["verified"])),
        "joint": int(a["joint"] >= b["joint"]),
        "failure": int(sum(a[k] for k in STATUS) <= sum(b[k] for k in STATUS)),
        "cut": int(a["t1_fail"] <= b["t1_fail"]),
        "fidelity": int(min(a[k] - b[k] for k in ("iou_ppm", "f1_ppm")) >= -2000 * n),
    }
    return {
        **t,
        "advance": int(all(t.values())),
        "beats_scale": int(a["verified"] > z["scale"]["verified"]),
    }


def contrasts(rows):
    keys = [(m, k) for m in METHODS if m != "aligned" for k in COMPARE]
    d = np.array(
        [
            [r["scores"]["aligned"][k] - r["scores"][m][k] for m, k in keys]
            for r in rows
        ],
        float,
    )
    d /= np.array([1e6 if k.endswith("_ppm") else 1 for m, k in keys])
    result = []
    for (m, k), x, (avg, lo, hi), c in zip(
        keys, d.T, interval(d), cluster([r["group"] for r in rows], d), strict=True
    ):
        if c["groups"] != 325 or c["delta_ppm"] != avg:
            raise ValueError("Changed signed groups")
        result.append(
            {
                "control": m,
                "metric": k,
                "higher": int(sum(x > 0)),
                "lower": int(sum(x < 0)),
                "ppm": int(avg),
                "lo": int(lo),
                "hi": int(hi),
                "group_lo": c["lo_ppm"],
                "group_hi": c["hi_ppm"],
            }
        )
    return result


def movement(data, m):
    out = {}
    for k in ("start_um", "end_um", "solve_um"):
        v = [r["motion"][m][k] for r in data if r["scores"][m]["valid"]]
        if k == "solve_um" and max(v, default=0) > 10000:
            raise ValueError("Projection outside budget")
        out[k] = round(sum(v) / len(v)) if v else 0
        out["max_" + k] = max(v, default=0)
        out["over_" + k] = sum(x > 10000 for x in v)
    return out


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Missing rank")
    totals = []
    moves = []
    for tag, n in N.items():
        data = [r for r in rows if tag in r["tags"]]
        if len(data) != n:
            raise ValueError("Different subset " + tag)
        z = {
            m: {k: sum(r["scores"][m][k] for r in data) for k in (*METRICS, *FAIL)}
            for m in METHODS
        }
        if tag == "all":
            decision = gate(z, n)
        for m, s in z.items():
            if sum(s[k] for k in (*STATUS, "valid")) != n:
                raise ValueError("Incomplete status")
            for k in ("iou_ppm", "f1_ppm"):
                s[k] = round(s[k] / n)
            totals.append({"support": tag, "method": m, "n": n, **s})
            moves.append(
                {"support": tag, "method": m, "valid": s["valid"], **movement(data, m)}
            )
    if [
        totals[0][k]
        for k in ("complete", "t2", "verified", "joint", "t1_fail", "iou_ppm", "f1_ppm")
    ] != [183, 181, 114, 58, 80, 741868, 768626]:
        raise ValueError("Different baseline")
    return {
        "projected_chord_scores.csv": totals,
        "projected_chord_motion.csv": moves,
        "projected_chord_pairs.csv": contrasts(rows),
        "projected_chord_gate.csv": [decision],
    }
