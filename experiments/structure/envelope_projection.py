"""Project a pinned edit against every command compatible with its original lengths."""

import numpy as np
from compare_visible_repairs import pair
from scipy.optimize import linprog
from screen_panel_edits import lengths, ratios
from solve_local_seam_graph import vertices

from experiments.structure import pinned_resize as local
from experiments.structure import seam_envelope as bounds
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges


def rules(p):
    graph = sorted(pair(s.a, s.b) for s in p.stitches)
    lens = lengths(p, {v for k in graph for v in k})
    loose = ratios(graph, lens)
    out = {"ratio": [(m, 0.01) for m in loose], "equal": [], "loose": [], "band": []}
    for (a, b), m in zip(graph, loose, strict=True):
        equal = ["seam_equal", a, b]
        close = abs(lens[a] - lens[b]) <= 3
        out["equal"].append((equal, 3.0) if close else (m, 0.01))
        out["loose"].append((m, 3.0))
        op = equal if close else (["ease", m[1], m[2], m[3] - 1] if m[3] <= 1.5 else m)
        out["band"].append((op, 3.0))
    return out


def lengths_by_stitch(p):
    return [
        (float(p.edge(s.a).length()), float(p.edge(s.b).length())) for s in p.stitches
    ]


def envelope(p):
    return [bounds.envelope(a, b) for a, b in lengths_by_stitch(p)]


def violations(p, bands):
    return [
        bounds.excess(rows, a, b)
        for rows, (a, b) in zip(bands, lengths_by_stitch(p), strict=True)
    ]


def step(parent, p, bands, active):
    # One slack per stitch regardless of the number of admissible commands.
    idx = {k: 2 * i for i, k in enumerate(active)}
    d = np.concatenate(
        [p.panels[k].vertices[j] - parent.panels[k].vertices[j] for k, j in active]
    )
    n = len(d)
    a = np.zeros((len(active) + sum(map(len, bands)), 2 * n + len(bands)))
    b = np.full(len(a), 10.0)
    for l in idx.values():
        a[l // 2, l : l + 2] = a[l // 2, n + l : n + l + 2] = 1.0
    i = len(idx)
    for j, (s, rows) in enumerate(zip(p.stitches, bands, strict=True)):
        for weights in rows:
            b[i] = 2.99
            for ref, w in zip((s.a, s.b), weights, strict=True):
                c = float(w)
                edge = p.edge(ref)
                b[i] -= c * edge.length()
                grads = edge.length_grad()
                for k, g in zip(vertices(p, ref), (grads[0], grads[-1]), strict=True):
                    if k in idx:
                        l = idx[k]
                        a[i, l : l + 2] += c * g
            b[i] += a[i, :n] @ d
            a[i, n : 2 * n] = -a[i, :n]
            a[i, 2 * n + j] = -1.0
            i += 1
    result = linprog(
        np.r_[np.full(2 * n, 0.02), np.ones(len(bands))],
        A_ub=a,
        b_ub=b,
        method="highs-ds",
    )
    if not result.success:
        raise RuntimeError(result.message)
    return (result.x[:n] - result.x[n : 2 * n] - d).reshape(-1, 2)


def solve(parent, edited, pin, bands):
    p = edited
    before = violations(p, bands)
    active = local.movable(
        p, pin, [(["seam_equal", s.a, s.b], 3.0) for s in p.stitches]
    )
    if not active:
        return p
    for _ in range(3):
        if not any(before):
            break
        motion = step(parent, p, bands, active)
        for scale in (1.0, 0.5, 0.25, 0.125):
            q = p.copy()
            for (name, j), v in zip(active, motion, strict=True):
                q.panels[name].vertices[j] += scale * v
            for name in sorted({k[0] for k in active}):
                q.panels[name].sync_edges()
            if _degenerate_edges(q, SolverConfig().min_edge_mm, p):
                continue
            after = violations(q, bands)
            if sum(after) + 1e-9 < sum(before) and not any(
                not x and y for x, y in zip(before, after, strict=True)
            ):
                p, before = q, after
                break
        else:
            break
    return p
