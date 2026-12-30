"""Rotate centered panel and edge samples. No roles, lengths or pairings are edited."""

import argparse
import math
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from score_stitch_program import parse_output
from seam_fragments import signature

from experiments.structure import command_error_classes as previous
from experiments.structure import signed_panel_cost as search
from sewable.core.geometry import Arc
from sewable.gen.stitch_program import compact

metrics = search.metrics
graph = search.graph
store = previous.store
SPEC = Path("docs/panel-rotation-transfer.md")
STUDY = "panel_rotation_transfer"
HISTORY = "bf45d7dedc60808a3fe22a823f9d26e559d8798e0337121eaf1ddbd44da18790"
ARCHIVES = {previous.STUDY: HISTORY, previous.DRAW: previous.ARCHIVES[previous.DRAW]}
ARMS = ("original", "fitted", "reverse", "bounded")
GROUPS = ("signed", "lost", "role", "control", "unseen", "novel")


def fit(x, y):
    dot = float((x * y).sum())
    cross = float((x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]).sum())
    return math.atan2(cross, dot) if math.hypot(dot, cross) > 1e-9 else 0.0


def rotate(points, theta):
    if theta == 0:
        return points
    c, s = math.cos(theta), math.sin(theta)
    return points @ np.array([[c, s], [-s, c]])


def clamp(theta, radius):
    if radius <= 0:
        return theta
    angle = 2 * math.asin(min(1, 10 / (2 * math.sqrt(2) * radius)))
    return math.copysign(min(abs(theta), angle), theta)


def radius(panel, center):
    r = 0.0
    for e in panel.edges:
        r = max(r, float(np.linalg.norm(np.asarray(e.pts) - center, axis=1).max()))
        if isinstance(e, Arc):
            c, rho, _, _ = e._angles()
            r = max(r, float(np.linalg.norm(c - center) + rho))
    return r


def chords(p, edges):
    z = [p.edge(k).pts for k in edges]
    return np.asarray([t[-1] - t[0] for t in z], dtype=float).reshape(-1, 2)


def matrix(x, y):
    return np.array([[metrics.chamfer_2d(a, b) for b in y] for a in x])


def assign(c):
    return list(zip(*linear_sum_assignment(c), strict=True))


def check(a, b, panels, edges):
    mapping = {x: edges[x] for x in a[2] if x in edges}
    hits = sum(
        mapping.get(v) is not None
        and u in mapping
        and mapping[u] in b[2]
        and b[2][mapping[u]][0] == mapping[v]
        for u, (v, _) in a[2].items()
        if u < v
    )
    signed = graph.signed(a, b, panels, mapping)
    panel = (
        graph.optimum(
            a,
            b,
            panels,
            {(x, y): 0 for x in a[2] for y in b[2] if panels[x[0]] == y[0]},
        )
        is not None
    )
    complete = hits * 2 == len(a[2])
    if signed and not (panel and complete):
        raise ValueError("Broken signed match")
    return {
        "panel": int(panel),
        "signed": int(signed),
        "complete": int(complete),
        "hits": hits,
    }


def compare(raw, gt):
    a, b = map(graph.system, (raw, gt))
    left, right = [metrics._geoms(t, 2.0, "centroid") for t in (raw, gt)]
    if len(left) != len(right) or len(a[2]) != len(b[2]):
        raise ValueError("Mismatched signed case")
    x = [p.samples for p in left]
    y = [p.samples for p in right]
    c = matrix(x, y)
    prices = {
        (u.name, v.name): c[i, j]
        for i, u in enumerate(left)
        for j, v in enumerate(right)
    }
    optimum = search.solve(a, b, prices, lambda _: (True, True))["order"]
    if optimum is None:
        raise ValueError("No signed witness")
    _, _, witness = optimum
    angles = []
    bounded = []
    for p in left:
        keys = a[0][p.name]
        theta = fit(chords(raw, keys), chords(gt, [witness[k] for k in keys]))
        angles.append(theta)
        bounded.append(clamp(theta, radius(raw.panels[p.name], p.centroid)))
    x_edges = [metrics._edge_samples(raw.panels[p.name], p.centroid) for p in left]
    y_edges = [metrics._edge_samples(gt.panels[p.name], p.centroid) for p in right]
    out = {}
    for arm, turn in zip(
        ARMS, ([0.0] * len(x), angles, [-t for t in angles], bounded), strict=True
    ):
        samples = [rotate(p, t) for p, t in zip(x, turn, strict=True)]
        if arm == "bounded" and any(
            abs(u - v).sum(1).max() > 10.000001 for u, v in zip(x, samples, strict=True)
        ):
            raise ValueError("Exceeded movement")
        cost = c if arm == "original" else matrix(samples, y)
        panels = {}
        edges = {}
        total = 0.0
        for i, j in assign(cost):
            u, v = left[i].name, right[j].name
            panels[u] = v
            total += cost[i, j]
            d = matrix([rotate(z, turn[i]) for z in x_edges[i]], y_edges[j])
            for l, m in assign(d):
                edges[u, int(l)] = v, int(m)
        out[arm] = {
            **check(a, b, panels, edges),
            "cd_um": round(total * 1000 / len(panels)),
        }
    return {
        "scores": out,
        "panels": len(left),
        "seams": len(a[2]) // 2,
        "large": sum(abs(t) > math.pi / 4 for t in angles),
        "clamped": sum(s != t for s, t in zip(angles, bounded, strict=True)),
    }


def evaluate(items, sig, ref):
    old, draw = items
    if old["input"][previous.DRAW] != sig[previous.DRAW]:
        raise ValueError("Drawing changed")
    result = {
        k: old[k] for k in ("signed", "group", "unseen", "novel", "donor", "fixed")
    }
    if not old["signed"]:
        return result
    entry = draw["entries"]["a"]["drawing"]
    p = parse_output(compact(entry["geometry"]), "geometry")[0]
    gt = previous.audit.reference(ref)[0]
    val = compare(p, gt)
    if val["scores"]["original"]["complete"] != old["fixed"]:
        raise ValueError("Original transfer mismatch")
    return {**result, **val}


def tables(rows):
    signed = [r for r in rows if r["signed"]]
    lost = [r for r in signed if not r["fixed"]]
    groups = {
        "signed": signed,
        "lost": lost,
        "role": [r for r in lost if not r["donor"]],
        "control": [r for r in signed if r["fixed"]],
        **{k: [r for r in signed if r[k]] for k in ("unseen", "novel")},
    }
    if len(rows) != 500 or [
        len(groups[k]) for k in ("signed", "role", "unseen", "novel")
    ] != [336, 78, 35, 7]:
        raise ValueError("Different cohort")
    scores = []
    stats = []
    for group, pop in groups.items():
        stats.append(
            {
                "group": group,
                "n": len(pop),
                **{
                    k: sum(r[k] for r in pop)
                    for k in ("panels", "large", "clamped", "seams")
                },
            }
        )
        for k in ARMS:
            z = [r["scores"][k] for r in pop]
            delta = [s["complete"] - r["fixed"] for r, s in zip(pop, z, strict=True)]
            scores.append(
                {
                    "group": group,
                    "arm": k,
                    "n": len(pop),
                    **{
                        key: sum(s[key] for s in z)
                        for key in ("panel", "signed", "complete", "hits", "cd_um")
                    },
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                    "regain_panel": sum(
                        d == 1 and not r["scores"]["original"]["panel"]
                        for d, r in zip(delta, pop, strict=True)
                    ),
                }
            )
    c = {(r["group"], r["arm"]): r["complete"] for r in scores}
    v = c["signed", "fitted"]
    a = v - c["signed", "original"]
    b = v - c["signed", "reverse"]
    h = c["role", "fitted"]
    panel = next(
        r["panel"] for r in scores if r["group"] == "role" and r["arm"] == "original"
    )
    gate = {
        "net": a,
        "over_reverse": b,
        "role": h,
        "panel_block": 78 - panel,
        "edge_block": panel,
        "advance": int(a >= 10 and b >= 10 and h >= 5),
    }
    return {
        "rotation_scores.csv": scores,
        "rotation_groups.csv": stats,
        "rotation_gate.csv": [gate],
    }


def run(root, paired, refs, full, published):
    meta = read(root / previous.STUDY / "protocol.json")
    if (
        meta["paired"] != digest(paired / "paired.json")
        or meta["refs"] != digest(refs)
        or meta["code"] != digest(Path(previous.__file__))
    ):
        raise ValueError("Invalid predecessor")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "paired": meta["paired"],
        "refs": meta["refs"],
        "modules": [
            digest(Path(k.__file__))
            for k in (store, previous, search, graph, metrics, previous.audit)
        ],
        "helpers": signature(("match_witness", "score_stitch_program")),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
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
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
