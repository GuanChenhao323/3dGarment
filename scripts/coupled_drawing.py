"""Jointly infer panel neighborhood weights using one linearized seam program."""

import json
import math
from itertools import product

import numpy as np
from draw_image_incidence import K, signature, slots
from scipy.optimize import linprog
from scipy.sparse import csr_matrix

from sewable.gen.schema import _decode_edge


def vertex_grad(token, start, end):
    """SGSL derivatives include the dependence of control points on the endpoints."""
    e = _decode_edge(token, start, end)
    length = e.length()
    if token[0] == "arc" and abs(token[1]) > 1e-9:
        h = float(np.linalg.norm(end - start)) / 2
        a = abs(float(token[1]))
        slope = 2 * h / a * math.atan2(a, h) - 1
        d = (end - start) / (2 * h) * slope
        return length, -d, d
    g = e.length_grad()
    if token[0] == "quad":
        return length, g[0] + g[1] / 2, g[2] + g[1] / 2
    if token[0] == "cubic":
        return length, g[0] + g[1], g[2] + g[3]
    return length, g[0], g[-1]


def basis(g, table, vocab, distance):
    neighbors = slots(g)
    result = {}
    for panel in g["panels"]:
        name = panel["name"]
        n = len(panel["verts"])
        ids, sigs, candidates = table[name, n]
        query = signature(name, n, neighbors, vocab)
        cost = distance[ids] + 2 * np.mean(sigs != query, axis=1)
        ix = np.argsort(cost, kind="stable")[:K]
        d = cost[ix] - cost[ix[0]]
        weights = np.exp(-2 * d / max(float(d[-1]), 1e-6))
        verts = np.array([json.loads(candidates[k])["verts"] for k in ix], float)
        mean = np.average(verts, axis=0, weights=weights)
        if not np.array_equal(np.rint(mean), panel["verts"]):
            raise ValueError("Wrong image neighborhood")
        result[name] = weights / weights.sum(), verts - mean, mean
    return result


def design(g, data):
    layout = {}
    w = []
    for name in sorted(data):
        z = data[name][0]
        layout[name] = slice(len(w), len(w) + len(z))
        w.extend(z)
    n = len(w)
    slopes = {}
    limits = []
    for p in g["panels"]:
        name = p["name"]
        idx = layout[name]
        _, delta, _mean = data[name]
        v = np.asarray(p["verts"], float)
        for i, t in enumerate(p["edges"]):
            j = (i + 1) % len(v)
            f, a, b = vertex_grad(t, v[i], v[j])
            deriv = np.zeros(n)
            deriv[idx] = delta[:, i] @ a + delta[:, j] @ b
            slopes[name, i] = f, deriv
            for sign in product((-1.0, 1.0), repeat=2):
                row = np.zeros(n)
                row[idx] = delta[:, i] @ sign
                limits.append(row)
    return np.asarray(w), layout, slopes, np.asarray(limits)


def fit(plan, prepared):
    w, layout, slopes, limits = prepared
    n = len(w)
    # Optimize the weight increments and penalize their absolute values and seam slacks.
    a = np.eye(n)
    select = np.zeros((len(layout), n))
    for i, k in enumerate(layout.values()):
        select[i, k] = 1
    cols = 2 * n + len(plan)
    lhs = np.zeros((2 * n + len(select) + len(limits) + 2 * len(plan), cols))
    rhs = np.zeros(len(lhs))
    lhs[:n, : 2 * n] = np.c_[a, -a]
    lhs[n : 2 * n, : 2 * n] = np.c_[-a, -a]
    j = 2 * n
    lhs[j : j + len(select), n : 2 * n] = select
    rhs[j : j + len(select)] = 1.0
    j += len(select)
    lhs[j : j + len(limits), :n] = limits
    rhs[j : j + len(limits)] = 40.0
    j += len(limits)
    for i, op in enumerate(plan):
        la, da = slopes[tuple(op[1])]
        lb, db = slopes[tuple(op[2])]
        if op[0] == "gather":
            lo = hi = 1 / op[3]
        elif op[0] == "ease":
            lo, hi = 1 / (1 + op[3]), 1.0
        elif op[0] == "seam_equal":
            lo = hi = 1.0
        else:
            raise ValueError("Unknown relation")
        for ca, cb in ((lo, -1.0), (-hi, 1.0)):
            lhs[j, :n] = ca * da + cb * db
            lhs[j, 2 * n + i] = -1
            rhs[j] = 1.0 - ca * la - cb * lb
            j += 1
    eq = np.zeros((len(select), cols))
    eq[:, :n] = select
    objective = np.r_[np.zeros(n), np.full(n, 2.0), np.ones(len(plan))]
    sol = linprog(
        objective,
        A_ub=csr_matrix(lhs),
        b_ub=rhs,
        A_eq=csr_matrix(eq),
        b_eq=np.zeros(len(eq)),
        bounds=[(-0.75 * t, t) for t in w] + [(0, None)] * (n + len(plan)),
        method="highs-ds",
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    x = sol.x[:n]
    if (
        np.max(abs(select @ x)) > 1e-6
        or np.max(select @ abs(x)) > 1.000001
        or np.max(limits @ x) > 40.000001
        or np.any(x < -0.75 * w - 1e-6)
        or np.any(x > w + 1e-6)
    ):
        raise ValueError("Weight budget violated")
    return {name: x[idx] for name, idx in layout.items()}


def draw(g, data, delta):
    panels = []
    max_motion = 0
    for p in g["panels"]:
        name = p["name"]
        _, basis, mean = data[name]
        v = np.rint(mean + np.einsum("i,ijk->jk", delta[name], basis)).astype(int)
        max_motion = max(max_motion, int(abs(v - p["verts"]).sum(1).max()))
        panels.append({**p, "verts": v.tolist()})
    if max_motion > 42:
        raise ValueError("Rounded drawing exceeded its budget")
    return {**g, "panels": panels}, max_motion
