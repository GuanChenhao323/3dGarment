"""Close incident curves with a variable finished length for each stitch."""

import math

import numpy as np
from metric_contour import ClosureError, carry, chords, shared
from probe_mate_length import curve

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import expand


def equations(obj, values, codes):
    ops = expand(obj, codes)
    lookup = {}
    vertices = []
    for p in obj["panels"]:
        base = len(vertices)
        if len(p["verts"]) != len(p["edges"]):
            raise ValueError("Expected cyclic panel")
        for j, x in enumerate(p["verts"]):
            lookup[p["name"], j] = (
                base + j,
                base + (j + 1) % len(p["verts"]),
                float(curve(p, j).length()),
            )
            vertices.append(x)
    i = []
    j = []
    lengths = []
    scales = []
    initial = []
    visited = set()
    for (a, b, _), code, v, op in zip(obj["stitches"], codes, values, ops, strict=True):
        if tuple(a) in visited or tuple(b) in visited or a == b:
            raise ValueError("Reused edge")
        visited.update((tuple(a), tuple(b)))
        x, y = shared(*v, code)
        z = y if tuple(op[2]) == tuple(b) else x
        initial.append(z)
        scales.extend((x / z, y / z))
        for edge in (a, b):
            k, l, length = lookup[tuple(edge)]
            i.append(k)
            j.append(l)
            lengths.append(length)
    v = np.asarray(vertices, float)
    i, j = np.array(i), np.array(j)
    orig = np.linalg.norm(v[j] - v[i], axis=1)
    if np.any(orig <= 1.0e-8):
        raise ClosureError("zero_chord")
    return v, i, j, np.asarray(lengths) / orig, np.asarray(scales), np.asarray(initial)


def linearize(v, i, j, k, r, z):
    d = v[j] - v[i]
    c = np.linalg.norm(d, axis=1)
    if c.min() < 1e-9:
        raise ClosureError("zero_chord")
    err = c * k - r * z.repeat(2)
    m = len(i)
    jac = np.zeros((m, 2 * len(v) + len(z)))
    rows = np.arange(m)
    for axis in (0, 1):
        deriv = k * d[:, axis] / c
        jac[rows, 2 * i + axis] = -deriv
        jac[rows, 2 * j + axis] = deriv
    jac[rows, 2 * len(v) + rows // 2] = -r
    return err, jac


def solve(v, i, j, k, r, z):
    for it in range(31):
        f, J = linearize(v, i, j, k, r, z)
        if abs(f).max() < 1e-6:
            return v, z, it
        if it == 30:
            break
        # Minimum Euclidean step in vertex coordinates and finished lengths, all in mm.
        step = np.linalg.lstsq(J, -f, rcond=1e-10)[0]
        dv = step[: v.size].reshape(-1, 2)
        dz = step[v.size :]
        for alpha in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625):
            w = v + alpha * dv
            t = z + alpha * dz
            if t.min() <= 1e-7:
                continue
            q = k * np.linalg.norm(w[j] - w[i], axis=1) - r * t.repeat(2)
            if q @ q < f @ f:
                v, z = w, t
                break
        else:
            break
    raise ClosureError("iteration")


def draw(obj, values, codes):
    v, i, j, k, r, z = equations(obj, values, codes)
    w, t, iterations = solve(v, i, j, k, r, z)
    pieces = []
    start = 0
    actual = {}
    for p in obj["panels"]:
        stop = start + len(p["verts"])
        old = v[start:stop]
        new = w[start:stop]
        edges = [
            carry(e, a, b)
            for e, a, b in zip(p["edges"], chords(old), chords(new), strict=True)
        ]
        q = {**p, "verts": new.tolist(), "edges": edges}
        pieces.append(q)
        for e in range(len(edges)):
            actual[p["name"], e] = float(curve(q, e).length())
        start = stop
    result = {**obj, "panels": pieces}
    for ix, op in enumerate(expand(obj, codes)):
        a, b = (actual[tuple(key)] for key in op[1:3])
        if not (
            math.isfinite(a + b)
            and abs(b - t[ix]) <= 1e-4
            and seam_line_residual(op[0], a, b, *op[3:]) <= 1e-4
        ):
            raise ClosureError("metric")
    return result, {
        "motion": float(abs(w - v).sum(1).max()),
        "steps": iterations,
        "initial": z.tolist(),
        "finished": t.tolist(),
    }
