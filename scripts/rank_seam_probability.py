"""Rescore fixed image-generated plans without loading any development target."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from fit_edge_budgets import read_fit
from fit_seam_spread import SPEC
from marginal_draw import seal
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from scipy.special import ndtr, roots_hermitenorm
from seam_fragments import signature

PLANS = "f14bb8103e48a42df558cedbc7fd504863a2d798b4207751107cda8fd0d25c24"
SPREAD = "7ef8128fbf3e5f662acc6948a7b81459f1306a478bfe7656bd7237a722dc00bb"
METHODS = ("procedure", "measured", "equal", "shift", "fixed")
NODES = {n: roots_hermitenorm(n) for n in (32, 64)}


def mass(d, r, sd, sr, lo, hi, n=32):
    """Medians in mm. Integrate the noisier variable analytically."""
    z, w = NODES[n]
    d, r, sd, sr, lo, hi = [
        v[..., None] for v in np.broadcast_arrays(d, r, sd, sr, lo, hi)
    ]
    if np.any((d <= 0) | (r <= 0) | (sd <= 0) | (sr <= 0) | (lo <= 0) | (hi < lo)):
        raise ValueError("Invalid lognormal or relation")
    outer = sd <= sr
    x = np.where(outer, d, r) * np.exp(np.minimum(sd, sr) * z)
    a = np.where(outer, lo * x - 3, (x - 3) / hi)
    b = np.where(outer, hi * x + 3, (x + 3) / lo)
    median = np.where(outer, r, d)
    sigma = np.maximum(sd, sr)
    with np.errstate(divide="ignore"):
        u = np.log(np.maximum(0, a) / median) / sigma
        v = np.log(b / median) / sigma
    sign = np.where(u > 0, -1, 1)
    p = sign * (ndtr(sign * v) - ndtr(sign * u))
    result = p @ w / np.sqrt(2 * np.pi)
    if not np.all(np.isfinite(result) & (result >= 0) & (result <= 1 + 1e-12)):
        raise ValueError("Invalid mass")
    return result.clip(1e-12, 1.0)


def bounds(op):
    if op == 0:
        return 0, 1.0, 1.0
    kind, side, v = op
    if side not in (0, 1) or not np.isfinite(v) or v <= 0:
        raise ValueError("Invalid direction or value")
    if kind == "ease":
        return side, 1 / (1 + v), 1.0
    if kind == "gather":
        return side, 1 / v, 1 / v
    raise ValueError("Invalid type")


def costs(plan, spread, n):
    edges = {}
    for label, t in plan["budgets"].items():
        for e, l, s in zip(
            np.flatnonzero(t["mask"]), t["lengths"], spread[t["key"]], strict=True
        ):
            edges[label, e] = (*l, *s)
    rows = []
    for (a, b, _), proc, meas in zip(
        plan["links"], plan["codes"]["procedure"], plan["codes"]["length"], strict=True
    ):
        pair = (edges.pop(tuple(a)), edges.pop(tuple(b)))
        for op in (proc, meas, 0):
            side, lo, hi = bounds(op)
            rows.append((*pair[side], *pair[1 - side], lo, hi))
    if edges or not rows:
        raise ValueError("Broken assignment")
    d, dm, dx, ds, dp, r, rm, rx, rs, rp, lo, hi = np.asarray(rows).T
    logs = np.log(
        mass(
            np.stack([d, dm, dx, d]),
            np.stack([r, rm, rx, r]),
            np.stack([ds, dp, ds, dp]),
            np.stack([rs, rp, rs, rp]),
            lo,
            hi,
            n,
        )
    )
    evidence = (logs - logs[1]).reshape(4, -1, 3).sum(1)
    terms = [*evidence[0], evidence[2, 0], evidence[3, 0]]
    return [float(plan["fine"] - v) for v in terms]


def rank(row, spread, n=32):
    plans = row["candidates"]
    mat = np.array([costs(p, spread, n) for p in plans])
    if len(plans) != 4 or not np.isfinite(mat).all() or row["pick"]["joint"] != 0:
        raise ValueError("Changed pool")
    point = int(np.argmin([p["costs"]["declared"] for p in plans]))
    if point != row["pick"]["declared"]:
        raise ValueError("Point selector drift")
    return dict(
        joint=0, point=point, **dict(zip(METHODS, mat.argmin(0).tolist(), strict=True))
    ), mat


def run(root, first):
    private(root)
    p = root / "edge_budget_plans"
    a, files = inputs(p, "all", "rank_edge_budgets")
    fit = root / "seam_spread"
    _, spread = read_fit(fit, "all")
    m = read(fit / "protocol.json")
    if not (
        digest(p / "all/done.json") == PLANS
        and digest(fit / "all/done.json") == SPREAD
        and digest(SPEC) == m["spec"]
        and digest(Path(__file__).with_name("fit_seam_spread.py")) == m["code"]
        and a["inputs"][2] == m["fit"]
    ):
        raise ValueError("Source mismatch")
    stamp = {
        "code_name": Path(__file__).name,
        "code": digest(Path(__file__)),
        "plans": PLANS,
        "fit": SPREAD,
        "spec": digest(SPEC),
        "helpers": {
            **a["helpers"],
            **signature(
                (
                    "fit_seam_spread",
                    "rank_edge_budgets",
                    "compare_vertex_transfer",
                    "draw_port_stream",
                )
            ),
        },
    }
    rows = []
    for i in PILOT if first else range(1, 501):
        row = checked(p, files, i)
        pick, mat = rank(row, spread)
        if i in PILOT:
            alt, other = rank(row, spread, 64)
            print(
                "pilot",
                i,
                "same picks",
                pick == alt,
                "max cost diff",
                np.max(np.abs(mat - other)),
            )
        rows.append(
            {
                "rank": i,
                "input": files[f"case_{i:03d}.json"],
                "pick": pick,
                "costs": mat.tolist(),
            }
        )
    out = root / "seam_probability"
    seal(out, stamp, rows, first)
    print(
        "switches",
        {k: sum(r["pick"][k] != 0 for r in rows) for k in pick},
        digest(out / ("first" if first else "all") / "done.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
