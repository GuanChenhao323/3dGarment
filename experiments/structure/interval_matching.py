"""Match free intervals as continuous pieces without dropping their geometric costs."""

import numpy as np
from match_witness import assign

from experiments.structure import sewn_mapping as geom
from sewable.eval import metrics

MODES = {
    "original": ("base", "base"),
    "arc": ("arc", "arc"),
    "generated": ("run", "base"),
    "target": ("base", "run"),
    "runs": ("run", "run"),
    "dense": ("dense", "dense"),
}


def segments(order, sewn):
    if not sewn or not sewn.issubset(order):
        raise ValueError("Missing anchor")
    anchor = next(i for i, k in enumerate(order) if k in sewn)
    steps = order[anchor:] + order[:anchor]
    result = []
    for k in steps:
        if k in sewn or result[-1][0] in sewn:
            result.append([k])
        else:
            result[-1].append(k)
    return sorted(result, key=lambda run: run[0])


def polyline(edge):
    t = np.linspace(0, 1, 257)
    if edge.kind == "line":
        return edge.start[None, :] + t[:, None] * (edge.end - edge.start)[None, :]
    if edge.kind == "arc":
        return np.stack([edge.point(float(z)) for z in t])
    return np.asarray(edge.point(t), float)


def sample(chain, step):
    points = np.concatenate(
        [a[::step] if not i else a[step::step] for i, a in enumerate(chain)]
    )
    if not np.isfinite(points).all():
        raise ValueError("Invalid geometry")
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    ticks = np.linspace(0, length[-1], 16)
    return np.column_stack([np.interp(ticks, length, q) for q in points.T])


def units(panel, sewn, need):
    center = metrics.polygon_centroid(metrics.panel_outline(panel))
    base = metrics._edge_samples(panel, center)
    runs = segments(geom.cycle(panel), sewn)
    dense = {i: polyline(e) for i, e in enumerate(panel.edges) if i not in sewn}
    result = {}
    for mode in need:
        seq = runs if mode in ("run", "dense") else [[i] for i in range(len(base))]
        result[mode] = [
            (
                run[0],
                base[run[0]]
                if run[0] in sewn or mode == "base"
                else sample([dense[k] for k in run], 1 if mode == "dense" else 2)
                - center,
            )
            for run in seq
        ]
    return result


def matches(p, g, left, right, modes):
    if not left or not right:
        return dict.fromkeys(modes, None)
    a = units(p, left, {MODES[t][0] for t in modes})
    b = units(g, right, {MODES[t][1] for t in modes})
    costs = {}
    out = {}
    for mode in modes:
        x, y = MODES[mode]
        u, v = a[x], b[y]
        d = np.empty((len(u), len(v)))
        for i, (_, l) in enumerate(u):
            for j, (_, r) in enumerate(v):
                key = id(l), id(r)
                if key not in costs:
                    costs[key] = metrics.chamfer_2d(l, r)
                d[i, j] = costs[key]
        out[mode] = {
            u[i][0]: v[j][0]
            for i, j in assign(d)
            if u[i][0] in left and v[j][0] in right
        }
    return out


def matcher(left, right):
    def match(p, g, align="centroid", max_cost_mm=None):
        if align != "centroid" or max_cost_mm is not None:
            raise ValueError("Unknown assignment convention")
        return matches(p, g, left[p.name], right[g.name], ["runs"])["runs"] or {}

    return match


def score(a, b, panels, d):
    hits = sum(
        1
        for u, (v, _) in a[2].items()
        if u < v and u in d and v in d and b[2][d[u]][0] == d[v]
    )
    complete = int(0 < 2 * hits == len(a[2]) == len(b[2]))
    signed = int(geom.signed(a, b, panels, d))
    if signed > complete:
        raise ValueError("Impossible signed match")
    return {"complete": complete, "signed": signed, "mapping": sorted(d.items())}


def evaluate(p, gt, panels):
    a, b = geom.system(p), geom.system(gt)
    left, right = [{k: {i for _, i in v} for k, v in s[0].items()} for s in (a, b)]
    if not (
        len(a[2]) == len(b[2]) > 0
        and all(not v or k in panels for k, v in left.items())
        and all(not v or k in panels.values() for k, v in right.items())
        and all(len(left[x]) == len(right[y]) for x, y in panels.items())
    ):
        return None
    maps = {m: {} for m in MODES}
    for x, y in panels.items():
        if left[x]:
            for k, matching in matches(
                p.panels[x], gt.panels[y], left[x], right[y], MODES
            ).items():
                maps[k].update({(x, u): (y, v) for u, v in matching.items()})
    return {k: score(a, b, panels, d) for k, d in maps.items()}, matcher(left, right)
