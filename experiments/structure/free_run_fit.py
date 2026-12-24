"""Refit only free intervals, preserving the generated sewn curves and their order."""

import itertools
from collections import Counter

import numpy as np
from guard_cut_geometry import failures
from score_coupled_images import displacement

from experiments.structure import interval_matching as alg
from sewable.core.geometry import CubicBezier
from sewable.eval import metrics

geom = alg.geom


def runs(p, system):
    result = {}
    for name, panel in p.panels.items():
        if not system[0][name]:
            continue
        seq = geom.cycle(panel)
        start = next(i for i, j in enumerate(seq) if (name, j) in system[2])
        for j in seq[start:] + seq[:start]:
            if (name, j) in system[2]:
                gap = []
                result[name, j] = gap
            else:
                gap.append(j)
    return result


def suggest(p, donor):
    if donor is None:
        return "rejected", []
    a, b = geom.system(p), geom.system(donor)
    if geom.signature(a) != geom.signature(b):
        return "order", []
    panels = {u: v for u, v, _ in metrics.match_panels(p, donor)["pairs"]}
    cost = {}
    for u, v in panels.items():
        x, y = [
            metrics._edge_samples(z, metrics.polygon_centroid(metrics.panel_outline(z)))
            for z in (p.panels[u], donor.panels[v])
        ]
        for i in a[0][u]:
            for j in b[0][v]:
                cost[i, j] = metrics.chamfer_2d(x[i[1]], y[j[1]])
    mapping = geom.optimum(a, b, panels, cost)
    if mapping is None:
        return "panels", []
    left, right = runs(p, a), runs(donor, b)
    out = []
    for u, v in sorted(mapping.items()):
        l, r = left[u], right[v]
        if bool(l) != bool(r):
            return "presence", []
        if len(l) == len(r):
            continue
        lengths = [float(donor.panels[v[0]].edges[i].length()) for i in r]
        out.append([u[0], l, lengths])
    return ("proposed" if out else "same"), out


def sample(edges, t):
    pts = np.concatenate([alg.polyline(e)[int(i > 0) :] for i, e in enumerate(edges)])
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if dist[-1] < 1e-6 or not np.isfinite(dist[-1]):
        raise ArithmeticError("Collapsed gap")
    return np.column_stack([np.interp(t * dist[-1], dist, x) for x in pts.T])


def fit(initial, solved, lengths, uniform):
    if not lengths or min(lengths) <= 1e-6 or not np.all(np.isfinite(lengths)):
        return None
    w = np.ones(len(lengths)) if uniform else np.asarray(lengths)
    knots = np.r_[0, np.cumsum(w) / sum(w)]
    t = np.linspace(0, 1, 65)
    a, b = 1 - t, t
    mat = np.column_stack((3 * a * a * b, 3 * a * b * b))
    pieces = []
    for l, r in itertools.pairwise(knots):
        points = sample(initial, l + (r - l) * t)
        if np.linalg.norm(points[-1] - points[0]) < 1e-3:
            return None
        ctrl = np.linalg.lstsq(
            mat,
            points - a[:, None] ** 3 * points[0] - b[:, None] ** 3 * points[-1],
            rcond=None,
        )[0]
        pieces.append(CubicBezier(points[0], *ctrl, points[-1]))
    final = [z.copy() for z in pieces]
    final[0].pts[0] = solved[0].start.copy()
    final[-1].pts[-1] = solved[-1].end.copy()
    grid = np.linspace(0, 1, 513)
    peak = max(
        np.linalg.norm(sample(orig, grid) - sample(new, grid), axis=1).max()
        for orig, new in ((initial, pieces), (solved, final))
    )
    if not np.isfinite(peak) or peak > 3:
        return None
    return [np.asarray(x.pts).tolist() for x in pieces], float(peak)


def rebuild(p, patches):
    result = p.copy()
    index = {k: k for k in p.stitched_edges()}
    for name in sorted({x[0] for x in patches}):
        obj = result.panels[name]
        parts = {ids[0]: (ids, pts) for panel, ids, pts in patches if panel == name}
        removed = {i for ids, _ in parts.values() for i in ids[1:]}
        edges = []
        roles = []
        widths = []
        for j in geom.cycle(obj):
            if j in removed:
                continue
            if j in parts:
                ids, pts = parts[j]
                seg = [CubicBezier(*np.asarray(row)) for row in pts]
                seg[0].pts[0] = obj.edges[j].start.copy()
                seg[-1].pts[-1] = obj.edges[ids[-1]].end.copy()
            else:
                if (name, j) in index:
                    index[name, j] = (name, len(edges))
                seg = [obj.edges[j]]
            edges.extend(seg)
            roles.extend([obj.roles[j]] * len(seg))
            widths.extend([obj.sa_mm[j]] * len(seg))
        n = len(edges)
        if any(
            not np.allclose(e.start, edges[j - 1].end, atol=1e-7, rtol=0)
            for j, e in enumerate(edges)
        ):
            raise ValueError("Gap in edited boundary")
        obj.vertices = np.stack([e.start for e in edges])
        obj.endpoints = [(i, (i + 1) % n) for i in range(n)]
        obj.edges = edges
        obj.roles = roles
        obj.sa_mm = widths
        obj.sync_edges()
    for s in result.stitches:
        s.a, s.b = index[tuple(s.a)], index[tuple(s.b)]
    if len(set(index.values())) != len(index):
        raise ValueError("Repeated port")
    for u, v in index.items():
        if p.edge(u).kind != result.edge(v).kind or not np.array_equal(
            p.edge(u).pts, result.edge(v).pts
        ):
            raise ValueError("Changed seam")
    if geom.signature(geom.system(p)) != geom.signature(geom.system(result)):
        raise ValueError("Changed order")
    return result


def change(p, q, items, uniform):
    stat = Counter()
    accepted = []
    peak = 0.0
    for name, ids, weights in items:
        panel = p.panels[name]
        if len({(panel.roles[j], panel.sa_mm[j]) for j in ids}) != 1:
            stat["metadata"] += 1
            continue
        try:
            proposal = fit(
                [panel.edges[j] for j in ids],
                [q.panels[name].edges[j] for j in ids],
                weights,
                uniform,
            )
        except ArithmeticError:
            proposal = None
        if proposal is None:
            stat["guard"] += 1
            continue
        pts, val = proposal
        peak = max(peak, val)
        accepted.append([name, ids, pts])
    if accepted:
        x, y = rebuild(p, accepted), rebuild(q, accepted)
        if displacement(x, y) > 10.00001:
            raise ValueError("Motion budget")
        if any(failures(z) for z in (p, q, x, y)):
            stat["unsafe"] += len(accepted)
            accepted = []
    return {"patches": accepted, "skips": dict(stat), "peak_um": round(peak * 1000)}
