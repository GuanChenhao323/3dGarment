"""Relax all stitch rules and split budgets. Bound reference endpoint reachability."""

import argparse
from itertools import permutations, product
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from decode_jacket_headers import ARMS, folder
from direct_gather_mode import finish
from draw_port_stream import checked
from external_8b_capacity import GRADES, archived, population
from grade_external_8b import truth
from grade_jacket_headers import streams
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.core.geometry import Arc, CubicBezier, Line, QuadBezier
from sewable.eval.metrics import match_panels, panel_outline, polygon_centroid

TOL = 0.01
RADII = (5, 10, 20, 50)
D4 = np.array(
    [
        np.diag([x, y]) @ perm
        for perm in (np.eye(2), np.eye(2)[::-1])
        for x, y in product((1, -1), repeat=2)
    ]
)


def curvature_bound(e):
    """Bound the second derivative in the original [0,1] parameter."""
    if isinstance(e, Line):
        return 0.0
    if isinstance(e, Arc):
        _, r, _, s = e._angles()
        return r * s * s
    if isinstance(e, (QuadBezier, CubicBezier)):
        degree = len(e.pts) - 1
        return (
            degree
            * (degree - 1)
            * np.linalg.norm(np.diff(e.pts, n=2, axis=0), axis=1).max()
        )
    raise ValueError("Unsupported edge")


def sample(e, tol=TOL):
    n = max(1, int(np.ceil(np.sqrt(curvature_bound(e) / (8 * tol)))))
    return np.stack([e.point(t) for t in np.linspace(0, 1, n + 1)])


def distances(poly, targets):
    a = poly[:-1]
    v = np.diff(poly, axis=0)
    d = targets[:, None] - a
    t = np.clip((d * v).sum(-1) / np.maximum((v * v).sum(-1), 1e-30), 0, 1)
    return np.linalg.norm(d - t[..., None] * v, axis=-1).min(-1)


def center(panel):
    return polygon_centroid(panel_outline(panel))


def table(p, g):
    # Shape [generated panel, reference panel, symmetry, stitch]. A panel that
    # contributes no endpoint to a stitch has zero required tolerance.
    panels = list(p.panels.values())
    targets = list(g.panels)
    cost = np.zeros((3, 3, len(D4), 4))
    for j, name in enumerate(targets):
        ref = g.panels[name]
        entries = [
            (i, k)
            for i, s in enumerate(g.stitches)
            for n, e in (s.a, s.b)
            if n == name
            for k in ref.endpoints[e]
        ]
        ids = [i for i, _ in entries]
        z = ref.vertices[[k for _, k in entries]] - center(ref)
        points = (z @ D4).reshape(-1, 2)
        for i, q in enumerate(panels):
            local = points + center(q)
            d = np.min([distances(sample(e), local) for e in q.edges], axis=0).reshape(
                len(D4), -1
            )
            for u, k in enumerate(ids):
                cost[i, j, :, k] = np.maximum(cost[i, j, :, k], d[:, u])
    return cost


def relax(cost, fixed):
    if not np.isfinite(cost).all() or sorted(fixed) != [0, 1, 2]:
        raise ValueError("Bad assignment")
    choices = np.array(list(permutations(range(3))))
    rotations = np.array(list(product(range(8), repeat=3)))
    # One assignment and one transform per panel for the entire design.
    full = cost[np.arange(3), choices[:, None, :], rotations[None, :, :], :].max(axis=2)
    orig = cost[np.arange(3), fixed, 0, :].max(axis=0)
    return {
        "fixed": orig[None, :],
        "permuted": full[:, 0],
        "symmetric": full.reshape(-1, 4),
    }


def evaluate(p, g):
    match = {a: b for a, b, _ in match_panels(p, g)["pairs"]}
    fixed = [list(g.panels).index(match[a]) for a in p.panels]
    costs = table(p, g)
    bounds = relax(costs, fixed)
    results = {}
    for k, v in bounds.items():
        results[k] = {}
        for r in RADII:
            possible = int((v <= r + TOL + 1e-8).sum(axis=1).max())
            certified = int((v < r - TOL - 1e-8).sum(axis=1).max())
            results[k][str(r)] = {
                "upper": possible,
                "inside": certified,
                "all_four": int(possible == 4),
                "any_join": int(possible > 0),
            }
    return {"fixed": fixed, "distances": costs.tolist(), "results": results}


def summarize(rows):
    scores = []
    for arm in ARMS:
        for k in ("fixed", "permuted", "symmetric"):
            for r in RADII:
                group = [row["values"][arm]["results"][k][str(r)] for row in rows]
                scores.append(
                    dict(
                        support="all",
                        method=arm + "_" + k,
                        radius=r,
                        n=len(group),
                        joins=4 * len(group),
                        **{f: sum(x[f] for x in group) for f in group[0]},
                    )
                )
    return {"scores.csv": scores}


def run(root, pred, grade, first):
    d = folder(root)
    m, prior = inputs(d / "span_grade", "all", "grade_curve_spans")
    if m["references"] != GRADES or m["spans"] != digest(d / "spans/all/done.json"):
        raise ValueError("Wrong reference archive")
    cases, data = streams(root)
    external, pf = population(pred)
    _, tf = archived(grade, GRADES)
    out = d / "span_bound"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "previous": digest(d / "span_grade/all/done.json"),
            "references": GRADES,
            "helpers": signature(
                (
                    "grade_curve_spans",
                    "grade_jacket_headers",
                    "grade_external_8b",
                    "decode_jacket_headers",
                    "score_stitch_program",
                )
            ),
            "modules": {
                k: digest(Path("sewable", k + ".py"))
                for k in ("core/pattern", "core/geometry", "eval/metrics")
            },
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "bound_curve_spans")[1]
    rows = []
    saved = {}
    for j, c in enumerate(cases[: 2 if first else 16], 1):
        i = c["rank"]
        g = truth(external[i - 1], pf, grade, tf, i)
        if (
            checked(d / "span_grade", prior, j)["external"] != i
            or len(g.stitches) != 4
            or len(g.panels) != 3
        ):
            raise ValueError("Wrong roster")
        row = {"source": h, "rank": j, "external": i, "values": {}}
        for arm in ARMS:
            p, _, _ = parse_output(data[j - 1][arm + "_both"]["text"], arm)
            row["values"][arm] = evaluate(p, g)
        name = f"case_{j:03d}.json"
        if pilot and j <= 2 and checked(out, pilot, j) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, summarize(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "pred", "grade"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
