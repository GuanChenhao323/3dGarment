"""Realize predicted arc lengths on a common cyclic panel scaffold."""

import argparse
import math
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_edge_balance import PRED
from paired_program_peers import DEVELOPMENT, archive, locked
from predict_edge_balance import METHODS
from predict_stitch_program import digest
from project_stitch_addresses import answers
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.core.geometry import Arc

PLAN = Path("docs/program-balance-closure.md")


class Rejected(ValueError):
    pass


def project(v, w):
    if not np.all(w > 0):
        raise ValueError("Invalid metric")
    inv = 1 / w
    return v - (inv / inv.sum())[:, None] * v.sum(axis=0)


def close(chords, wanted, sewn):
    w = 0.01 + sewn.astype(float)
    orig = np.linalg.norm(chords, axis=1)
    if orig.min() < 1e-9:
        raise Rejected("Zero chord")
    cur = chords
    for _ in range(20):
        norm = np.linalg.norm(cur, axis=1)
        unit = cur / np.maximum(norm, 1e-12)[:, None]
        tiny = norm < 1e-12
        unit[tiny] = chords[tiny] / orig[tiny, None]
        v = (0.01 * chords + unit * (wanted * sewn)[:, None]) / w[:, None]
        cur = project(v, w)
    if not np.isfinite(cur).all() or np.linalg.norm(cur.sum(axis=0)) > 1e-6:
        raise Rejected("Closure")
    return cur


def transform(panel, verts):
    p = panel
    if p.vertices.shape != verts.shape or not np.isfinite(verts).all():
        raise Rejected("Invalid vertices")
    for (a, b), e in zip(p.endpoints, p.edges, strict=True):
        x, y = p.vertices[a], p.vertices[b]
        u, v = verts[a], verts[b]
        if np.array_equal(x, u) and np.array_equal(y, v):
            continue
        d = y - x
        den = float(d @ d)
        if den < 1e-18:
            raise Rejected("No direction")
        s = float(d @ (v - u)) / den
        t = float(np.array([-d[1], d[0]]) @ (v - u)) / den
        mat = np.array([[s, -t], [t, s]])
        for j in range(1, len(e.pts) - 1):
            e.pts[j] = u + mat @ (e.pts[j] - x)
        if isinstance(e, Arc):
            e.radius *= math.hypot(s, t)
    p.vertices[:] = verts
    p.sync_edges()


def build(panel, targets):
    n = len(panel.edges)
    if not targets:
        return panel.vertices.copy(), 0
    order = np.array([k[0] for k in panel.endpoints])
    if not panel.is_loop() or sorted(order) != list(range(len(panel.vertices))):
        raise Rejected("Not a cycle")
    verts = panel.vertices[order]
    chords = np.roll(verts, -1, axis=0) - verts
    lengths = np.array([e.length() for e in panel.edges])
    if min(lengths) <= 1e-9:
        raise Rejected("Zero length")
    desired = np.array([targets.get(j, l) for j, l in enumerate(lengths)])
    mask = np.array([j in targets for j in range(n)])
    target_chords = np.linalg.norm(chords, axis=1) * desired / lengths
    new = close(chords, target_chords, mask)
    v = np.vstack([np.zeros(2), new[:-1].cumsum(axis=0)])
    delta = v - v.mean(axis=0) + verts.mean(axis=0) - verts
    x = verts.copy()
    x[order] = delta
    maximum = np.abs(x).sum(axis=1).max()
    frac = 40 / maximum if maximum > 40 else 1.0
    area = panel.area()
    import copy

    for h in range(9):
        proposal = panel.vertices + (frac / 2**h) * x
        points = proposal[order]
        if np.min(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)) < 0.1:
            continue
        trial = copy.deepcopy(panel)
        transform(trial, proposal)
        if area * trial.area() > 0:
            return proposal, h
    raise Rejected("Winding or collapse")


def restore(p, x):
    q = p.copy()
    if x.keys() != p.panels.keys():
        raise ValueError("Different panel inventory")
    for k, v in x.items():
        transform(q.panels[k], np.asarray(v, dtype=float))
    return q


def draw(p, records, m):
    import json

    targets = {k: {} for k in p.panels}
    for key, row in records.items():
        for (name, j), value, raw in zip(
            json.loads(key), row["lengths"][m], row["lengths"]["raw"], strict=True
        ):
            if abs(p.edge((name, j)).length() - raw) > 1e-7 or j in targets[name]:
                raise ValueError("Changed edge")
            targets[name][j] = value
    if sum(map(len, targets.values())) != 2 * len(p.stitches):
        raise ValueError("Lost pair")
    x = {}
    back = 0
    movement = 0.0
    try:
        if m == "raw":
            return {"status": "ok", "motion": 0.0, "halves": 0}
        for k, panel in p.panels.items():
            vertices, h = build(panel, targets[k])
            back += h
            movement = max(
                movement, float(np.max(np.abs(vertices - panel.vertices).sum(axis=1)))
            )
            x[k] = vertices.tolist()
        if movement > 40.00001:
            raise ValueError("Exceeded range")
        q = restore(p, x)
        for k, panel in q.panels.items():
            for a, b in zip(p.panels[k].edges, panel.edges, strict=True):
                if not math.isclose(
                    a.length() * b.chord(),
                    b.length() * a.chord(),
                    rel_tol=1e-5,
                    abs_tol=1e-5,
                ):
                    raise Rejected("Shape drift")
    except Rejected as exc:
        return {"status": "rejected", "reason": str(exc)}
    return {"status": "ok", "vertices": x, "motion": movement, "halves": back}


def run(val, root, first):
    locked(val / "graded.json", DEVELOPMENT)
    b = root / "edge_balance"
    src = b / "predict"
    meta, idx = inputs(src, "all", "predict_edge_balance")
    if digest(src / "all/done.json") != PRED:
        raise ValueError("Changed predictions")
    _, texts, _ = answers(val.parent / "paired", val, False)
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "pred": PRED,
        "plan": digest(PLAN),
        "helpers": {
            **meta["helpers"],
            **signature(("predict_edge_balance", "grade_edge_balance")),
        },
        "geometry": digest(Path("sewable/core/geometry.py")),
    }

    def evaluate(i, name):
        r = checked(src, idx, i)
        drawings = {}
        from score_stitch_program import ERRORS

        try:
            p, ops, err = parse_output(texts["program"][i - 1], "program")
        except ERRORS:
            p = None
        if p is not None:
            if err or ops is None:
                raise ValueError("Missing rules")
            drawings = {m: draw(p, r["predictions"], m) for m in METHODS}
        elif r["predictions"]:
            raise ValueError("Changed rejection")
        return {"input": idx[name], "drawings": drawings}

    archive(b / "closure", stamp, first, evaluate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
