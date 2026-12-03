"""Certify a 3-mm cut-outline match after any chosen proper rigid alignment in 2D."""

import numpy as np
from bound_pattern_contour_distance import samples
from scipy.spatial import cKDTree

NAMES = tuple(f"{s}_sleeve_{p}" for s in ("right", "left") for p in ("f", "b"))


def boundary(panel):
    edges = [samples(e, 0.25) for e in panel.edges]
    return np.vstack([p for p, _ in edges]), max(e for _, e in edges)


def rigid_upper(panel, other):
    a, ea = boundary(panel)
    b, eb = boundary(other)
    a = a - (a.max(axis=0) + a.min(axis=0)) / 2
    b = b - (b.max(axis=0) + b.min(axis=0)) / 2
    ta, tb = cKDTree(a), cKDTree(b)
    aa = a[np.linspace(0, len(a) - 1, min(len(a), 128), dtype=int)]
    bb = b[np.linspace(0, len(b) - 1, min(len(b), 128), dtype=int)]

    def direction(s):
        v = np.linalg.eigh(np.cov(s.T))[1][:, -1]
        return np.arctan2(v[1], v[0])

    offset = direction(bb) - direction(aa)
    best = float("inf")
    for angle in (0, offset, offset + np.pi, offset + np.pi / 2, offset - np.pi / 2):
        co, si = np.cos(angle), np.sin(angle)
        rot = np.array([[co, si], [-si, co]])
        t = np.zeros(2)
        for itr in range(9):
            if itr in (0, 8):
                forward = tb.query(a @ rot + t)[0].max() + ea
                backward = ta.query((b - t) @ rot.T)[0].max() + eb
                best = min(best, max(forward, backward))
                if best <= 3:
                    return best
            if itr < 8:
                nearest = b[tb.query(aa @ rot + t)[1]]
                u, _, vh = np.linalg.svd(
                    (aa - aa.mean(axis=0)).T @ (nearest - nearest.mean(axis=0))
                )
                if np.linalg.det(u @ vh) < 0:
                    u[:, -1] *= -1
                rot = u @ vh
                t = nearest.mean(axis=0) - aa.mean(axis=0) @ rot
    return best


def certify(p, target, lower):
    if not set(NAMES) <= set(p.panels) & set(target.panels):
        return {"rigid_sleeves": "missing"}
    if lower > 3:
        return {"rigid_sleeves": "certified_fail"}
    upper = max(rigid_upper(p.panels[k], target.panels[k]) for k in NAMES)
    return {
        "rigid_sleeves": "certified_pass" if upper <= 3 else "unresolved",
        "rigid_upper_mm": upper,
    }
