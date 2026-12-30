"""Audit fixed panel transpositions without changing an independent score."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read

from experiments.structure import grade_panel_swap as grade
from experiments.structure import trace_panel_swap as trace
from sewable.eval import metrics

STUDY = "panel_distance_audit"
SPEC = Path("docs/panel-distance-audit.md")
store = trace.store
screen = trace.screen
draw = trace.draw
ARCHIVES = {
    trace.STUDY: "fcc7f5d4e9eb07ed23fd6ea42b197d2c252580e8c213c939f5bfc1a5b1b1ad81",
    grade.STUDY: "3deccffe5cc78896517f687f174579bac88b59f4e24bcff73c17d6628f965301",
    draw.STUDY: "d6a3263eae49a9a1ce5dac0c1df1a5565f57163625e6a6cfe3b884c3800d285f",
    "corner_draw": draw.ARCHIVES["corner_draw"],
}
METHODS = ("support", "curve_support", "chord", "sample", "segment", "reference")
EPS = 1e-8


def support(p):
    delta = np.roll(p, -1, axis=0) - p
    w = np.linalg.norm(delta, axis=1)
    center = np.sum((p + delta / 2) * w[:, None], axis=0) / max(1e-6, w.sum())
    a = np.arange(16) * np.pi / 8
    return ((p - center) @ np.array([np.cos(a), np.sin(a)])).max(axis=0)


def shape(panel):
    v = np.asarray(panel.vertices, dtype=float)
    p = metrics.panel_outline(panel)
    q = p - metrics.polygon_centroid(p)
    return {
        "support": support(v),
        "curve_support": support(p),
        "chord": metrics.resample_closed(v - metrics.polygon_centroid(v)),
        "sample": metrics.resample_closed(q, min_n=32, max_n=32),
        "segment": q,
        "reference": metrics.resample_closed(q),
    }


def to_segments(x, y):
    d = np.roll(y, -1, axis=0) - y
    h = x[:, None] - y
    t = np.clip((h * d).sum(2) / np.maximum(1e-18, (d * d).sum(1)), 0, 1)
    return np.linalg.norm(h - t[:, :, None] * d, axis=2).min(axis=1).mean()


def cost(a, b, m):
    if m.endswith("support"):
        return np.abs(a[m] - b[m]).mean()
    if m == "segment":
        return (to_segments(a["sample"], b[m]) + to_segments(b["sample"], a[m])) / 2
    return metrics.chamfer_2d(a[m], b[m])


def gap(p, t, m):
    return float(
        sum(cost(x, t[1 - j], m) - cost(x, t[j], m) for j, x in enumerate(p)) / 2
    )


def measure(a, b, gt, proxy):
    maps = [{u: v for u, v, _ in metrics.match_panels(p, gt)["pairs"]} for p in (a, b)]
    keys = trace.transposition(*maps)
    if not keys:
        raise ValueError("Lost exchange")
    target = [shape(gt.panels[maps[0][i]]) for i in keys]
    rows = [[shape(p.panels[i]) for i in keys] for p in (a, b)]
    z = {m: [gap(x, target, m) for x in rows] for m in METHODS}
    if not np.allclose(z["support"], proxy["gaps"], rtol=0, atol=1e-7):
        raise ValueError("Support mismatch")
    if z["reference"][0] < -EPS or z["reference"][1] > EPS:
        raise ValueError("Contradictory assignment")
    return z


def evaluate(items, sig, ref):
    hist, final, row, old = items
    if (
        hist["input"][draw.STUDY] != sig[draw.STUDY]
        or hist["input"]["corner_draw"] != sig["corner_draw"]
        or final["input"][screen.STUDY] != hist["input"][screen.STUDY]
        or not final["selected"]
    ):
        raise ValueError("Wrong case")
    designs = {
        "coupled": draw.entry(old, "coupled_image")["drawing"],
        **{k: v["drawing"] for k, v in row["drawings"].items()},
    }
    scores = final["scores"]
    flags = {k: [s["raw"]["complete"], s["final"]["joint"]] for k, s in scores.items()}
    out = []
    for z in hist["cases"]:
        if "proxy" not in z:
            continue
        a, b = z["arm"], z["control"]
        w, l = (a, b) if z["event"] == "gain" else (b, a)
        if not flags[w][0] or flags[l][0]:
            raise ValueError("Different transition")
        d = measure(
            trace.parsed(designs[w]["geometry"]),
            trace.parsed(designs[l]["geometry"]),
            screen.audit.reference(ref)[0],
            z["proxy"],
        )
        out.append({"arm": a, "control": b, "gaps": d})
    return {"flags": flags, "changes": out}


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Population")
    stats = []
    links = []
    for a, b in screen.CONTRASTS:
        cases = [
            z["gaps"]
            for r in rows
            for z in r["changes"]
            if (z["arm"], z["control"]) == (a, b)
        ]
        for m in METHODS:
            v = [q[m] for q in cases]
            stats.append(
                {
                    "arm": a,
                    "control": b,
                    "method": m,
                    "n": len(v),
                    "win": sum(x > EPS for x, y in v),
                    "loss": sum(y < -EPS for x, y in v),
                    "reverse": sum(x > EPS and y < -EPS for x, y in v),
                    "tie": sum(min(abs(x), abs(y)) <= EPS for x, y in v),
                    "small": sum(min(abs(x), abs(y)) < 0.1 for x, y in v),
                }
            )
        for i, t in enumerate(("neither", "loss", "gain", "both")):
            seq = [
                r["flags"] for r in rows if 2 * r["flags"][a][0] + r["flags"][b][0] == i
            ]
            count = [0] * 4
            for z in seq:
                count[2 * z[a][1] + z[b][1]] += 1
            links.append(
                {
                    "arm": a,
                    "control": b,
                    "initial": t,
                    "n": len(seq),
                    "neither": count[0],
                    "loss": count[1],
                    "gain": count[2],
                    "both": count[3],
                    "gain_coupled": sum(
                        z[a][1] * (1 - z[b][1]) * z["coupled"][1] for z in seq
                    ),
                }
            )
    return {"panel_distance_costs.csv": stats, "panel_distance_transfer.csv": links}


def run(root, paired, refs, full, published):
    h = read(root / trace.STUDY / "protocol.json")
    if (
        h["paired"] != digest(paired / "paired.json")
        or h["refs"] != digest(refs)
        or h["code"] != digest(Path(trace.__file__))
    ):
        raise ValueError("Drift")
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": h["paired"],
        "refs": h["refs"],
        "modules": [
            digest(Path(m.__file__)) for m in (metrics, trace, screen, grade, store)
        ],
    }
    pop = store.old.cohort(paired, refs)
    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
