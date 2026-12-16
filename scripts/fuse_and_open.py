"""Transport sewing instructions across a planar seam fusion and a separate opening."""

from collections import Counter

import numpy as np
from compare_visible_repairs import pair
from guard_cut_geometry import failures
from solve_local_seam_graph import residual

from sewable.core.pattern import Panel, Pattern, Stitch


def motifs(graph):
    sizes, links = graph
    if len(sizes) != 4 or len(links) != 6:
        return []
    pairs = [tuple(sorted((a[0], b[0]))) for a, b, _ in links]
    counts = Counter(pairs)
    if any(x == y for x, y in counts) or sorted(counts.values()) != [1, 1, 2, 2]:
        return []
    if any(
        len({x for edge, n in counts.items() if n == freq for x in edge}) != 4
        for freq in (1, 2)
    ):
        return []
    i, j = [t for t, k in enumerate(pairs) if counts[k] == 1]
    return [(i, j), (j, i)]


def transform(p, ops, merge, opening):
    """Join two equal straight cuts by an orientation-preserving rigid motion.

    Only the 2D sewing line and stitch rules survive. No claim of 3D placement,
    finishing, symmetry, or valid supervision for the source front image.
    """
    s = p.stitches[merge]
    t = p.stitches[opening]
    if len({s.a[0], s.b[0], t.a[0], t.b[0]}) != 4:
        raise ValueError("Need disjoint seams")
    opmap = {pair(*o[1:3]): o for o in ops}
    if len(opmap) != len(ops) or len(opmap) != len(p.stitches):
        raise ValueError("Invalid declaration map")
    a, b = p.edge(s.a), p.edge(s.b)
    if not s.flip or opmap[pair(s.a, s.b)][0] != "seam_equal":
        return "direction_or_rule", None
    if (
        a.kind != "line"
        or b.kind != "line"
        or a.length() < 1
        or abs(a.length() - b.length()) > 1e-7
    ):
        return "shape_or_length", None
    u, v = (a.start - a.end) / a.length(), (b.end - b.start) / b.length()
    cs, sn = u @ v, v[0] * u[1] - v[1] * u[0]
    rotation = np.array([[cs, -sn], [sn, cs]])
    moves = {}
    joined = []
    panel = "union"
    while panel in p.panels:
        panel += "_"
    for side, (name, j) in enumerate((s.a, s.b)):
        old = p.panels[name]
        if not old.is_loop():
            raise ValueError("Expected contiguous edges")
        for z in range(1, len(old.edges)):
            idx = (j + z) % len(old.edges)
            e = old.edges[idx].copy()
            if side:
                e.pts = [rotation @ (x - b.start) + a.end for x in e.pts]
            moves[(name, idx)] = (panel, len(joined))
            joined.append(e)
    n = len(joined)
    if any(
        np.linalg.norm(e.end - joined[(i + 1) % n].start) > 1e-6
        for i, e in enumerate(joined)
    ):
        raise ValueError("Unclosed union")
    united = Panel(
        panel,
        np.stack([e.start for e in joined]),
        [(i, (i + 1) % n) for i in range(n)],
        joined,
    )
    united.sync_edges()
    new = {panel: united}
    for k, v0 in p.panels.items():
        if k in (s.a[0], s.b[0]):
            continue
        new[k] = v0.copy()
        new[k].placement = {}
        moves.update({(k, i): (k, i) for i in range(len(v0.edges))})
    for name, j in (t.a, t.b):
        new[name].roles[j] = "opening"
    links = []
    mapped = []
    for i, st in enumerate(p.stitches):
        if i in (merge, opening):
            continue
        op = opmap[pair(st.a, st.b)]
        links.append(Stitch(moves[st.a], moves[st.b], st.flip))
        mapped.append(
            [op[0], list(moves[tuple(op[1])]), list(moves[tuple(op[2])]), *op[3:]]
        )
    q = Pattern("planar_edit", new, links)
    if len(set(moves.values())) != len(moves):
        raise ValueError("Duplicated edge")
    for x, y in moves.items():
        if abs(p.edge(x).length() - q.edge(y).length()) > 1e-5:
            raise ValueError("Rigid motion changed length")
    for v1, o in zip(links, mapped, strict=True):
        if pair(v1.a, v1.b) != pair(*o[1:3]):
            raise ValueError("Unpaired operation")
    for src, dst in zip(
        (
            opmap[pair(st.a, st.b)]
            for i, st in enumerate(p.stitches)
            if i not in (merge, opening)
        ),
        mapped,
        strict=True,
    ):
        if abs(residual(p, src) - residual(q, dst)) > 1e-5:
            raise ValueError("Changed residual")
    if failures(q):
        return "cut_failure", None
    return "ok", (q, mapped, moves)
