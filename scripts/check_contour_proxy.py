"""Compare shape descriptors against frozen panel-level assignment failures."""

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from edge_assignment_gap import graph
from grade_conditional_links import STRATA
from match_witness import EPS, assign, total
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from scipy.spatial import ConvexHull
from scipy.spatial.distance import cdist
from score_coupled_images import cohort
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from sewable.eval.metrics import _geoms, chamfer_2d, polygon_centroid, resample_closed
from sewable.gen.stitch_program import compact

METHODS = ("vertex", "curve", "chord64", "curve64", "hull64", "curve128", "dense")
SOURCES = {
    "panel_swaps": "check_panel_swaps",
    "edge_gap_v2": "audit_edge_assignment",
    "draw": "draw_conditional_links",
}


def support(x):
    theta = np.arange(16) * np.pi / 8
    return (
        (x - (x.max(0) + x.min(0)) / 2) @ np.stack([np.cos(theta), np.sin(theta)])
    ).max(0)


def sampled(x, n):
    return resample_closed(x - polygon_centroid(x), min_n=n, max_n=n)


def features(vertices, curve, dense):
    hull = ConvexHull(curve).vertices
    # Qhull gives cyclic order, but its first vertex is arbitrary.
    h = np.roll(hull, -int(hull.argmin()))
    x, y = curve.T
    if x @ np.roll(y, -1) < y @ np.roll(x, -1):
        h = np.r_[h[:1], h[:0:-1]]
    return {
        "vertex": support(vertices),
        "curve": support(curve),
        "chord64": sampled(vertices, 64),
        "curve64": sampled(curve, 64),
        "hull64": sampled(curve[h], 64),
        "curve128": sampled(curve, 128),
        "dense": dense,
    }


def price(a, b, method):
    if method in ("vertex", "curve"):
        return float(np.mean((a - b) ** 2))
    if method == "dense":
        return chamfer_2d(a, b)
    d = cdist(a, b)
    return float((d.min(0).mean() + d.min(1).mean()) / 2)


def gap(c, options):
    if not np.isfinite(c).all() or len(options) == 0:
        raise ValueError("Invalid costs")
    diff = float(c[np.arange(len(c)), options].sum(1).min()) - total(c, assign(c))
    if diff < -EPS:
        raise ValueError("Invalid Hungarian minimum")
    return diff


def encode(p):
    geoms = _geoms(p, 2.0, "centroid")
    names = [g.name for g in geoms]
    keys = graph(names, [(tuple(s.a), tuple(s.b)) for s in p.stitches])
    desc = [
        features(p.panels[g.name].vertices, p.panels[g.name].outline(0.1), g.samples)
        for g in geoms
    ]
    return keys, names, desc


def evaluate(base, gt, old):
    d = base["drawings"][base["owners"]["joint"]]["entries"]["separate"]["drawing"]
    left, names, a = encode(parse_output(compact(d["geometry"]), "geometry")[0])
    right, targets, b = encode(gt)
    idx = {k: i for i, k in enumerate(targets)}
    options = []
    for m in nx.algorithms.isomorphism.MultiGraphMatcher(
        left, right
    ).isomorphisms_iter():
        if len(options) >= 20000:
            raise ValueError("Permutation limit")
        options.append([idx[m[k]] for k in names])
    options = np.asarray(options, dtype=int)
    proof = old["proof"]
    if proof and len(options) != proof["permutations"]:
        raise ValueError("Missing permutations")
    res = {}
    for k in METHODS:
        cost = np.array([[price(x[k], y[k], k) for y in b] for x in a])
        res[k] = gap(cost, options)
    if (res["dense"] > EPS) != (old["reason"] == "panel") or (
        proof and abs(res["dense"] - proof["panel_gap"]) > EPS
    ):
        raise ValueError("Did not reproduce original gap")
    return res


def tables(rows, first):
    scores = []
    for tag, n in STRATA.items():
        g = [r for r in rows if tag in r["tags"]]
        if not first and len(g) != n:
            raise ValueError("Wrong support")
        if not g:
            continue
        for kind in ("wrong", "complete", "panel", "edge", "tied"):
            part = [r for r in g if r["reason"] == kind]
            # For wrong graphs there is no incidence-preserving assignment.
            for method in METHODS:
                fields = {"flagged": 0, "only_this": 0, "only_curve64": 0, "both": 0}
                for row in part:
                    if kind == "wrong":
                        continue
                    a = row["gap"][method] > EPS
                    b = row["gap"]["curve64"] > EPS
                    fields["flagged"] += int(a)
                    fields["only_this"] += int(a and not b)
                    fields["only_curve64"] += int(b and not a)
                    fields["both"] += int(a and b)
                scores.append(
                    dict(
                        support=tag,
                        method=method,
                        metric=kind,
                        n=len(part),
                        evaluated=0 if kind == "wrong" else len(part),
                        **fields,
                    )
                )
    return {"scores.csv": scores}


def run(paired, refs, root, first):
    private(root)
    files, meta = {}, {}
    for k, v in SOURCES.items():
        meta[k], files[k] = inputs(root / k, "all", v)
    cfg = meta["panel_swaps"]
    hashes = {k: digest(root / k / "all/done.json") for k in SOURCES}
    if (
        cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
        or any(hashes[k] != cfg["sources"][k] for k in ("draw", "edge_gap_v2"))
    ):
        raise ValueError("Inputs changed")
    out = root / "contour_proxy"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "plan": digest(Path("docs/contour-proxy.md")),
            "paired": cfg["paired"],
            "refs": cfg["refs"],
            "helpers": {
                **cfg["helpers"],
                **signature((*SOURCES.values(), "edge_assignment_gap")),
            },
            "modules": cfg["modules"],
            "sources": hashes,
        },
    )
    stamp = digest(out / "protocol.json")
    prev = None if first else inputs(out, "first", "check_contour_proxy")[1]
    truth = cohort(paired, refs)
    saved = {}
    rows = []
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        sig = {k: f[name] for k, f in files.items()}
        data = {k: checked(root / k, files[k], i) for k in SOURCES}
        audit = data["panel_swaps"]
        old = data["edge_gap_v2"]["results"]["joint"]
        reason = old["reason"]
        if (
            reason != audit["reason"]
            or reason == "limited"
            or any(sig[k] != audit["input"][k] for k in ("draw", "edge_gap_v2"))
        ):
            raise ValueError("Mismatched case")
        z = (
            {}
            if reason == "wrong"
            else evaluate(data["draw"], reference(truth[i - 1])[0], old)
        )
        row = {
            "source": stamp,
            "rank": i,
            "input": sig,
            "reason": reason,
            "tags": audit["tags"],
            "gap": z,
        }
        if prev and i in PILOT and checked(out, prev, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / name, row)
        rows.append(row)
        saved[name] = digest(out / name)
        if i % 50 == 0:
            print("checked", i, flush=True)
    finish(out, "first" if first else "all", saved, tables(rows, first))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
