"""Check the continuous bound against dense nearest neighbors and oracle rescalings."""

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
from scipy.spatial import cKDTree
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.core.geometry import Arc, Line
from sewable.eval.metrics import panel_outline, polygon_centroid

STEP = 0.5
TRANSFORM = np.array(
    [
        np.diag([i, j]) @ p
        for p in (np.eye(2), np.eye(2)[::-1])
        for i, j in product((1, -1), repeat=2)
    ]
)
ORIENTATIONS = np.array(list(product(range(8), repeat=3)))


def dense(e, factor):
    if isinstance(e, Arc):
        c, r, a, s = e._angles()
        n = max(1, int(np.ceil(abs(s) * r * factor / STEP)))
        angle = np.linspace(a, a + s, n + 1)
        return c + r * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    bound = (len(e.pts) - 1) * np.linalg.norm(np.diff(e.pts, axis=0), axis=1).max()
    t = np.linspace(0.0, 1.0, max(1, int(np.ceil(bound * factor / STEP))) + 1)
    if isinstance(e, Line):
        return e.start + (e.end - e.start) * t[:, None]
    return e.point(t)


def cloud(p, factor):
    return np.vstack([dense(e, factor) for e in p.edges]) - polygon_centroid(
        panel_outline(p)
    )


def geometry(p, g):
    ratio = np.sqrt(
        sum(abs(q.area()) for q in g.panels.values())
        / sum(abs(q.area()) for q in p.panels.values())
    )
    scores = {k: np.zeros((3, 3, 8, 4)) for k in ("native", "area", "box")}
    for j, (name, ref) in enumerate(g.panels.items()):
        # Use curve endpoints directly instead of vertex indices.
        obs = [
            (l, point)
            for l, s in enumerate(g.stitches)
            for k, t in (s.a, s.b)
            if k == name
            for point in (ref.edges[t].start, ref.edges[t].end)
        ]
        z = np.stack([v for _, v in obs]) - polygon_centroid(panel_outline(ref))
        for i, q in enumerate(p.panels.values()):
            for swapped in range(2):
                box = (
                    np.ptp(panel_outline(ref), axis=0)
                    / np.ptp(panel_outline(q), axis=0)[:: (-1 if swapped else 1)]
                )
                factor = max(1.0, float(ratio), float(box.max()))
                pts = cloud(q, factor)
                if swapped:
                    pts = pts[:, ::-1]
                offsets = 4 * swapped
                targets = np.stack(
                    [z * np.array([x, y]) for x, y in product((1, -1), repeat=2)]
                )
                for key, scale in (("native", 1.0), ("area", ratio), ("box", box)):
                    dist = cKDTree(pts * scale).query(targets)[0]
                    for u, (l, _) in enumerate(obs):
                        prev = scores[key][i, j, offsets : offsets + 4, l]
                        np.maximum(prev, dist[:, u], out=prev)
    return scores


def count(cost, r):
    # Enumerate the symmetry choices jointly under each single permutation.
    best = 0
    for perm in permutations(range(3)):
        votes = np.ones((len(ORIENTATIONS), 4), dtype=bool)
        for i, j in enumerate(perm):
            votes &= cost[i, j, ORIENTATIONS[:, i], :] <= r
        best = max(best, int(votes.sum(axis=1).max()))
    return best


def validate(p, g, old):
    scores = geometry(p, g)
    delta = scores["native"] - np.asarray(old["distances"])
    if delta.min() < -0.010001 or delta.max() > STEP / 2 + 0.010001:
        raise ValueError("Curve distance discrepancy")
    result = {}
    for name, cost in scores.items():
        result[name] = {}
        for r in (10, 20, 50):
            lower = count(cost, r)
            upper = count(cost, r + STEP / 2 + 1e-8)
            if name == "native":
                prior = old["results"]["symmetric"][str(r)]
                if lower > prior["upper"] or upper < prior["inside"]:
                    raise ValueError("Incompatible bounds")
            result[name][str(r)] = {
                "lower": lower,
                "upper": upper,
                "complete": int(lower == 4),
                "possible": int(upper == 4),
            }
    return {"max_um": int(np.ceil(np.abs(delta).max() * 1000)), "scores": result}


def summarize(rows):
    table = []
    for arm in ARMS:
        group = [r["results"][arm] for r in rows]
        for method in group[0]["scores"]:
            for radius in (10, 20, 50):
                block = [x["scores"][method][str(radius)] for x in group]
                table.append(
                    dict(
                        support="all",
                        method=arm + "_" + method,
                        radius=radius,
                        n=len(rows),
                        joins=4 * len(rows),
                        identity=sum(r["identity"] for r in rows),
                        max_um=max(x["max_um"] for x in group),
                        **{k: sum(v[k] for v in block) for k in block[0]},
                    )
                )
    return {"scores.csv": table}


def run(root, pred, grade, first):
    d = folder(root)
    m, prior = inputs(d / "span_bound", "all", "bound_curve_spans")
    if m["references"] != GRADES or m["previous"] != digest(
        d / "span_grade/all/done.json"
    ):
        raise ValueError("Wrong reference")
    cases, data = streams(root)
    external, pf = population(pred)
    _, tf = archived(grade, GRADES)
    out = d / "span_scale"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "previous": digest(d / "span_bound/all/done.json"),
            "references": GRADES,
            "helpers": signature(
                (
                    "bound_curve_spans",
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
    pilot = None if first else inputs(out, "first", "audit_span_scale")[1]
    rows = []
    saved = {}
    for j, c in enumerate(cases[: 2 if first else 16], 1):
        i = c["rank"]
        g = truth(external[i - 1], pf, grade, tf, i)
        old = checked(d / "span_bound", prior, j)
        if old["external"] != i or len(g.stitches) != 4 or len(g.panels) != 3:
            raise ValueError("Wrong roster")
        control = geometry(g, g)["native"]
        if max(control[t, t, 0].max() for t in range(3)) > 1e-5:
            raise ValueError("Identity test failed")
        row = {"source": h, "rank": j, "external": i, "identity": 4, "results": {}}
        for arm in ARMS:
            p, _, _ = parse_output(data[j - 1][arm + "_both"]["text"], arm)
            row["results"][arm] = validate(p, g, old["values"][arm])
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
