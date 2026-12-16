"""Local closed-chain motions that keep each oriented seam curve rigid."""

import numpy as np
from guard_cut_geometry import failures

from sewable.core.pattern import Pattern
from sewable.gen.schema import _decode_panel

STEPS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def intersections(a, b, r, s):
    u = b - a
    d = np.linalg.norm(u)
    if d < 1e-8 or d > r + s + 1e-9 or d < abs(r - s) - 1e-9:
        return
    u = u / d
    x = (r * r - s * s + d * d) / (2 * d)
    h = np.sqrt(max(0.0, r * r - x * x))
    n = np.array([-u[1], u[0]])
    for sign in (1, -1):
        yield a + x * u + sign * h * n


def variants(v):
    for step in STEPS:
        for start in range(len(v)):
            for direction in (1, -1):
                idx = (start + direction * np.arange(4)) % len(v)
                a, b, c, d = v[idx]
                arm = b - a
                l = np.linalg.norm(arm)
                if l < 1e-7 or step > 2 * l:
                    continue
                co = 1 - 0.5 * (step / l) ** 2
                si = np.sqrt(max(0.0, 1.0 - co * co))
                for sign in (1, -1) if step else (1,):
                    x = a + co * arm + sign * si * np.array([-arm[1], arm[0]])
                    for y in intersections(
                        x, d, np.linalg.norm(b - c), np.linalg.norm(c - d)
                    ):
                        w = v.copy()
                        w[idx[1:3]] = x, y
                        delta = abs(v - w).sum(axis=1).max()
                        if 1e-6 < delta <= 10:
                            yield w


def rotate(panel, w):
    v = np.asarray(panel["verts"], float)
    bound = abs(v - w).sum(axis=1).max()
    edges = list(panel["edges"])
    for i, e in enumerate(panel["edges"]):
        j = (i + 1) % len(v)
        if np.array_equal(v[[i, j]], w[[i, j]]):
            continue
        a, b = v[j] - v[i], w[j] - w[i]
        l = np.linalg.norm(a)
        if l < 1e-7 or abs(l - np.linalg.norm(b)) > 1e-7:
            raise ValueError("Invalid pivot")
        c = (a @ b) / (l * l)
        s = (a[0] * b[1] - a[1] * b[0]) / (l * l)
        rot = np.array([[c, -s], [s, c]])
        if e[0] == "arc":
            # Distance from chord midpoint bounded by chord half-length + |sagitta|.
            mid = (w[i] + w[j] - v[i] - v[j]) / 2
            radial = np.sqrt(2.0) * np.linalg.norm(b - a) / l * (l / 2 + abs(e[1]))
            bound = max(bound, abs(mid).sum() + radial)
        elif e[0] in ("quad", "cubic"):
            offsets = [rot @ z for z in e[1:]]
            edges[i] = [e[0], *[z.tolist() for z in offsets]]
            for k, (old, new) in enumerate(zip(e[1:], offsets, strict=True)):
                shift = (
                    (w[i] + w[j] - v[i] - v[j]) / 2
                    if e[0] == "quad"
                    else (w[i] - v[i] if k == 0 else w[j] - v[j])
                )
                bound = max(bound, abs(shift + new - old).sum())
        elif e != ["line"]:
            raise ValueError("Unknown edge")
    return float(bound), dict(panel, verts=w.tolist(), edges=edges)


def repair(panel):
    if "ep" in panel or len(panel["verts"]) < 4:
        return None, 0, 0.0
    candidates = []
    for w in variants(np.asarray(panel["verts"], float)):
        bound, d = rotate(panel, w)
        if bound <= 10:
            candidates.append((bound, d))
    for n, (bound, z) in enumerate(sorted(candidates, key=lambda c: c[0]), 1):
        issues = []
        p = _decode_panel(z, issues, 0)
        if (
            not issues
            and p is not None
            and not failures(Pattern("panel", {p.name: p}, []))
        ):
            return z, n, bound
    return None, len(candidates), 0.0
