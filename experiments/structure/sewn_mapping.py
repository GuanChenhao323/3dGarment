"""Sewn-edge assignment and exact least-cost signed cyclic correspondence."""

import numpy as np
from match_witness import EPS, assign
from stitch_topology import contour_key

from sewable.eval.metrics import _edge_samples, _geoms, chamfer_2d

VARIANTS = {
    "original": (1, 1),
    "generated": (2, 1),
    "reference": (1, 2),
    "both": (2, 2),
    "sewn": (0, 0),
}


def port_system(cycles, seams):
    # Oriented successor and its inverse are implicit in each cycle.
    mate = {}
    for a, b, f in seams:
        if a in mate or b in mate or a == b:
            raise ValueError("Repeated partner")
        mate[a] = (b, int(f))
        mate[b] = (a, int(f))
    succ = {}
    keys = {}
    for p, edges in cycles.items():
        used = [(p, i) for i in edges if (p, i) in mate]
        keys[p] = used
        succ.update(zip(used, used[1:] + used[:1], strict=True))
    if set(succ) != set(mate):
        raise ValueError("Unknown endpoint")
    return keys, succ, mate


def cycle(panel):
    index = {a: i for i, (a, b) in enumerate(panel.endpoints)}
    out = []
    j = 0
    for _ in panel.edges:
        out.append(j)
        j = index[panel.endpoints[j][1]]
    if j or len(set(out)) != len(panel.edges):
        raise ValueError("Not a simple cycle")
    return out


def system(pattern):
    return port_system(
        {k: cycle(p) for k, p in pattern.panels.items()},
        [(tuple(s.a), tuple(s.b), s.flip) for s in pattern.stitches],
    )


def signature(system, flips=True):
    keys, _, mate = system
    pos = {a: (p, i) for p, ports in keys.items() for i, a in enumerate(ports)}
    seams = [(pos[a], pos[b], f if flips else 0) for a, (b, f) in mate.items() if a < b]
    return contour_key({k: max(1, len(v)) for k, v in keys.items()}, seams)


def signed(a, b, panels, mapping):
    keys, succ, mate = a
    dest, nxt, peer = b
    return (
        bool(mate)
        and set(panels) == set(keys)
        and set(panels.values()) == set(dest)
        and len(panels) == len(dest)
        and set(mapping) == set(mate)
        and len(mapping) == len(peer)
        and set(mapping.values()) == set(peer)
        and all(
            panels[u[0]] == v[0]
            and mapping[succ[u]] == nxt[v]
            and (mapping[mate[u][0]], mate[u][1]) == peer[v]
            for u, v in mapping.items()
        )
    )


def propagate(a, b, panels, u, v):
    _, succ, mate = a
    _, nxt, peer = b
    todo = [(u, v)]
    out = {}
    used = set()
    while todo:
        x, y = todo.pop()
        if x in out:
            if out[x] != y:
                return None
            continue
        if panels[x[0]] != y[0] or y in used or mate[x][1] != peer[y][1]:
            return None
        out[x] = y
        used.add(y)
        todo.extend(((succ[x], nxt[y]), (mate[x][0], peer[y][0])))
    return out


def optimum(a, b, panels, cost):
    left, _, mate = a
    right, _, peer = b
    if (
        len(left) != len(right)
        or set(left) != set(panels)
        or set(right) != set(panels.values())
        or not mate
        or len(mate) != len(peer)
    ):
        return None
    if any(len(v) != len(right[panels[k]]) for k, v in left.items()):
        return None
    remaining = set(mate)
    chosen = {}
    while remaining:
        u = min(remaining, key=lambda x: (len(left[x[0]]), x))
        options = []
        for v in right[panels[u[0]]]:
            m = propagate(a, b, panels, u, v)
            if m is not None:
                options.append((sum(cost[x, y] for x, y in m.items()), v, m))
        if not options:
            return None
        mapping = min(options)[-1]
        chosen.update(mapping)
        remaining.difference_update(mapping)
    if not signed(a, b, panels, chosen):
        raise ValueError("Broken correspondence")
    return chosen


def samples(panel, center, used):
    base = _edge_samples(panel, center)
    halves = {}
    for i, e in enumerate(panel.edges):
        if i not in used:
            pts = (
                np.stack(
                    [
                        np.asarray(e.point(float(t)), dtype=float).reshape(2)
                        for t in np.linspace(0, 1, 31)
                    ]
                )
                - center
            )
            halves[i] = (pts[:16], pts[15:])
    pieces = {}
    for k in range(3):
        pieces[k] = [
            (i, x)
            for i, v in enumerate(base)
            for x in ((v,) if i in used or k == 1 else halves[i] if k else ())
        ]
    return pieces


def edge_maps(l, r, ls, rs):
    lookup = {}
    matrix = {}
    result = {}
    for name, (a, b) in VARIANTS.items():
        cost = np.empty((len(l[a]), len(r[b])))
        for i, (p, u) in enumerate(l[a]):
            for j, (q, v) in enumerate(r[b]):
                key = (id(u), id(v))
                if key not in lookup:
                    lookup[key] = chamfer_2d(u, v)
                cost[i, j] = lookup[key]
                if p in ls and q in rs:
                    matrix[p, q] = cost[i, j]
        result[name] = [
            (l[a][i][0], r[b][j][0])
            for i, j in assign(cost)
            if l[a][i][0] in ls and r[b][j][0] in rs
        ]
    return result, matrix


def compare(p, gt):
    a, b = system(p), system(gt)
    left, right = [_geoms(x, 2.0, "centroid") for x in (p, gt)]
    distances = np.array(
        [[chamfer_2d(u.samples, v.samples) for v in right] for u in left]
    )
    panels = {}
    maps = {k: {} for k in VARIANTS}
    cost = {}
    for i, j in assign(distances):
        u, v = left[i], right[j]
        x, y = u.name, v.name
        panels[x] = y
        ls = {e for _, e in a[0][x]}
        rs = {e for _, e in b[0][y]}
        if not ls or not rs:
            continue
        l = samples(p.panels[x], u.centroid, ls)
        r = samples(gt.panels[y], v.centroid, rs)
        assignments, matrix = edge_maps(l, r, ls, rs)
        for k, pairs in assignments.items():
            maps[k].update({(x, t): (y, w) for t, w in pairs})
        cost.update({((x, t), (y, w)): z for (t, w), z in matrix.items()})
    n = len(a[2]) // 2
    m = len(b[2]) // 2
    results = {}
    for k, d in maps.items():
        hits = sum(
            1
            for x, (y, _) in a[2].items()
            if x < y and x in d and y in d and b[2][d[x]][0] == d[y]
        )
        results[k] = {
            "matched": hits,
            "complete": int(hits == n == m and n > 0),
            "signed": int(signed(a, b, panels, d)),
            "changed": int(d != maps["original"]),
        }
        if results[k]["signed"] > results[k]["complete"]:
            raise ValueError("Impossible cyclic hit")
    compatible = signature(a) == signature(b) and n > 0
    gap = None
    best = optimum(a, b, panels, cost)
    if best is None:
        reason = "panel" if compatible else "order"
    else:
        if not compatible:
            raise ValueError("Unexpected signed mapping")
        gap = float(
            sum(cost[x, y] for x, y in best.items())
            - sum(cost[x, y] for x, y in maps["sewn"].items())
        )
        if gap < -EPS or (results["sewn"]["signed"] and gap > EPS):
            raise ValueError("Incorrect optimum")
        reason = (
            "signed"
            if results["sewn"]["signed"]
            else "tied"
            if gap <= EPS
            else "positive"
        )
    return {
        "results": results,
        "reason": reason,
        "gap": gap,
        "maps": {k: sorted(v.items()) for k, v in maps.items()},
        "best": sorted(best.items()) if best else [],
        "panels": panels,
        "oriented": int(compatible),
    }
