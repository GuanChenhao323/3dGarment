"""Exact least-cost panel bijections under directed sewing order."""

import numpy as np
from match_witness import assign

from experiments.structure import sewn_mapping as geom
from sewable.core.pattern import _euler_xyz_matrix


def components(s):
    ports, _, mate = s
    seen = set()
    out = []
    for p in sorted(ports):
        if p in seen:
            continue
        group = [p]
        seen.add(p)
        for q in group:
            for u in ports[q]:
                r = mate[u][0][0]
                if r not in seen:
                    group.append(r)
                    seen.add(r)
        out.append(sorted(group))
    return out


def induced(a, b, root, target):
    left, succ, mate = a
    right, nxt, peer = b
    todo = [(root, target)]
    out = {}
    panels = {}
    used = set()
    while todo:
        x, y = todo.pop()
        if x in out:
            if out[x] != y:
                return None
            continue
        p, q = x[0], y[0]
        if p not in panels:
            if q in panels.values() or len(left[p]) != len(right[q]):
                return None
            panels[p] = q
        if panels[p] != q or y in used or mate[x][1] != peer[y][1]:
            return None
        out[x] = y
        used.add(y)
        todo.extend(((succ[x], nxt[y]), (mate[x][0], peer[y][0])))
    return panels, out


def minimum(a, b, cost):
    left, right = components(a), components(b)
    if len(left) != len(right):
        raise ValueError("Different component count")
    d = np.full((len(left), len(right)), np.inf)
    choices = {}
    for i, ps in enumerate(left):
        u = min(ps, key=lambda p: len(a[0][p]))
        for j, qs in enumerate(right):
            if sorted(len(a[0][k]) for k in ps) != sorted(len(b[0][k]) for k in qs):
                continue
            if not a[0][u]:
                candidates = [({u: qs[0]}, {})]
            else:
                candidates = (induced(a, b, a[0][u][0], v) for q in qs for v in b[0][q])
            for pair in candidates:
                if pair is None:
                    continue
                m, _ = pair
                if sorted(m) != ps or sorted(m.values()) != qs:
                    raise ValueError("Missing component")
                z = sum(cost[p, m[p]] for p in ps)
                if z < d[i, j]:
                    d[i, j] = z
                    choices[i, j] = pair
    panels = {}
    mapping = {}
    for i, j in assign(d):
        m, r = choices[i, j]
        panels.update(m)
        mapping.update(r)
    if not geom.signed(a, b, panels, mapping):
        raise ValueError("Invalid witness")
    return panels, mapping


def feasible(a, b, panels):
    if (
        set(panels) != set(a[0])
        or set(panels.values()) != set(b[0])
        or len(a[0]) != len(b[0])
    ):
        return False
    if any(len(v) != len(b[0][panels[k]]) for k, v in a[0].items()):
        return False
    for ps in components(a):
        p = ps[0]
        if a[0][p] and not any(
            geom.propagate(a, b, panels, a[0][p][0], v) is not None
            for v in b[0][panels[p]]
        ):
            return False
    return True


def pose(panel, centroid):
    q = panel.placement
    r = _euler_xyz_matrix(q["rotation"])
    center = r[:, :2] @ centroid + np.asarray(q["translation"])
    return center, r[:, 2]


def descriptors(p, panels):
    return np.array([pose(p.panels[t.name], t.centroid) for t in panels])


def costs(a, b, x, y):
    shape = np.array([[geom.chamfer_2d(p.samples, q.samples) for q in b] for p in a])
    same = np.array([[p.name == q.name for q in b] for p in a])
    center, normal = np.linalg.norm(x[:, None] - y[None, :], axis=-1).transpose(2, 0, 1)
    u, v = np.linalg.norm(
        np.roll(x, 1, axis=0)[:, None] - y[None, :], axis=-1
    ).transpose(2, 0, 1)
    return {
        "shape": shape,
        "center": shape + 0.1 * center,
        "normal": shape + 10 * normal,
        "pose": shape + 0.1 * center + 10 * normal,
        "shift": shape + 0.1 * u + 10 * v,
        "name": shape + (~same) * (1 + len(a) * shape.max()),
    }
