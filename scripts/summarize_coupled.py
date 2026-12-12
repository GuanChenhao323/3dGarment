"""Pair all unseen designs. Endpoint scoring and contour rematching are separate runs."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, record_json
from summarize_visual_archive import rows
from summarize_visual_mates import interval, write

ARMS = ("equal", "visual_geometry", "visual_program", "declared")
MODES = ("independent", "coupled")
SUM = ["n_seams", "valid", "rejected", "failed", "before", "blocked", "ceiling", "draft_pass", "after", "pass_all", "cut_pass", "t1_fail", "fixed", "harmed"]
MEAN = ["mean_vertex_um", "motion_um"]
MAX = ["drawing_max", "solve_max_um"]
EFFECTS = ["before", "blocked", "ceiling", "after", "pass_all", "cut_pass", "t1_fail", "fixed", "harmed", "mean_vertex_um", "motion_um"]
SHAPE = ["iou_ppm", "f1_ppm", "cd_um"]


def collect(data, n, shape):
    by = {(mode, m): {} for mode in MODES for m in ARMS}
    for r in data:
        i = int(r["rank"])
        group = by[(r["mode"], r["method"])]
        if i in group or not 1 <= i <= 500:
            raise ValueError("Repeated or invalid design")
        x = {k: int(r[k]) for k in (["valid"] + SHAPE if shape else SUM + MEAN + MAX)}
        if x["valid"] != 1:
            raise ValueError("Do not calculate conditional means after failure")
        if not shape and (
            x["after"] != x["before"] - x["fixed"] + x["harmed"]
            or x["blocked"] > x["after"]
            or x["pass_all"] != int(x["after"] == 0)
            or x["cut_pass"] != int(x["pass_all"] and not x["t1_fail"])
            or x["solve_max_um"] > 10000
            or x["drawing_max"] > (42 if r["mode"] == "coupled" else 0)
        ):
            raise ValueError("Inconsistent endpoint")
        group[i] = x
    ids = sorted(by[MODES[0], ARMS[0]])
    if len(ids) != n or any(sorted(g) != ids for g in by.values()):
        raise ValueError("Incomplete paired designs")
    if not shape and any(len({g[i]["n_seams"] for g in by.values()}) != 1 for i in ids):
        raise ValueError("Changed seam count")
    return {
        k: {metric: np.array([g[i][metric] for i in ids]) for metric in g[ids[0]]}
        for k, g in by.items()
    }


def summarize(data, n, shape=False):
    arrays = collect(data, n, shape)
    totals = []
    for (mode, m), v in arrays.items():
        row = {"mode": mode, "method": m, "n": n}
        if not shape:
            row.update({k: int(v[k].sum()) for k in SUM})
            row.update({k: int(v[k].max()) for k in MAX})
        row.update({k: round(v[k].mean()) for k in (SHAPE if shape else MEAN)})
        totals.append(row)
    pairs = [(("coupled", m), ("independent", m)) for m in ARMS]
    pairs += [
        (("coupled", "visual_program"), ("coupled", m))
        for m in ARMS
        if m != "visual_program"
    ]
    names = SHAPE if shape else EFFECTS
    effects = []
    for a, b in pairs:
        delta = np.column_stack([arrays[a][k] - arrays[b][k] for k in names])
        for k, d, (mu, lo, hi) in zip(names, delta.T, interval(delta), strict=True):
            effects.append(
                {
                    "mode_a": a[0],
                    "method_a": a[1],
                    "mode_b": b[0],
                    "method_b": b[1],
                    "metric": k,
                    "n": n,
                    "higher": int((d > 0).sum()),
                    "lower": int((d < 0).sum()),
                    "same": int((d == 0).sum()),
                    "mean_x1e6": mu,
                    "lo_x1e6": lo,
                    "hi_x1e6": hi,
                }
            )
    return totals, effects


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--shape", action="store_true")
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    totals, effects = summarize(rows(a.source), 4 if a.pilot else 111, a.shape)
    a.out.mkdir(parents=True, exist_ok=False)
    record_json(
        a.out / "protocol.json",
        {"code": digest(Path(__file__)), "source": digest(a.source)},
    )
    write(a.out / "summary.csv", totals)
    write(a.out / "contrasts.csv", effects)
