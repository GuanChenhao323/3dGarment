"""Backtrack a common endpoint LP step using only predicted rules and cut geometry."""

from collections import Counter

import networkx as nx
import numpy as np
from solve_local_seam_graph import endpoint_step, residual, vertices

from sewable.check.config import CheckConfig
from sewable.check.report import Report
from sewable.check.t1_cut import check_t1
from sewable.core.pattern import Pattern
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

SCALES = (1.0, 0.5, 0.25, 0.125, 0.0)


def failures(p, names=None):
    # Segment numbers depend on tessellation. Count self-intersection failures per panel.
    q = (
        p
        if names is None
        else Pattern(p.name, {k: p.panels[k] for k in sorted(names)}, [])
    )
    report = Report(p.name)
    check_t1(q, report, CheckConfig())
    return Counter(
        (x.ids["panel"], x.check, x.ids.get("vertex"), x.ids.get("edge"))
        for x in report.failures("T1")
    )


def groups(p, ops, step, split):
    links = nx.Graph()
    links.add_nodes_from(step)
    index = []
    for op in ops:
        keys = sorted({v for a in op[1:3] for v in vertices(p, a) if v in step})
        nx.add_path(links, keys)
        index.append(keys)
    blocks = (
        sorted(sorted(b) for b in nx.connected_components(links))
        if split
        else [sorted(step)]
    )
    mapping = {v: i for i, b in enumerate(blocks) for v in b}
    seams = [[] for _ in blocks]
    for j, keys in enumerate(index):
        if keys:
            i = mapping[keys[0]]
            if any(mapping[k] != i for k in keys):
                raise ValueError("Cross-block coupling")
            seams[i].append(j)
    return blocks, seams


def move(p, step, blocks, levels):
    q = p.copy()
    for b, level in zip(blocks, levels, strict=True):
        for k in b:
            q.panels[k[0]].vertices[k[1]] += SCALES[level] * step[k]
    for name in {k[0] for k in step}:
        q.panels[name].sync_edges()
    return q


def guarded(p, ops, split, *, step=None, initial=None):
    if step is None:
        step = endpoint_step(p, ops)
    if not step:
        return p, []
    blocks, seams = groups(p, ops, step, split)
    before = np.array([residual(p, op) for op in ops])
    initial = failures(p) if initial is None else initial
    levels = [0] * len(blocks)
    while True:
        active = {i for i, v in enumerate(levels) if v < len(SCALES) - 1}
        if not active:
            return p, levels
        q = move(p, step, blocks, levels)
        after = np.array([residual(q, op) for op in ops])
        retry = set()
        for i in active:
            ix = seams[i]
            if (
                not ix
                or not np.isfinite(after[ix]).all()
                or np.any((before[ix] <= 3) & (after[ix] > 3))
                or np.maximum(after[ix] - 2.99, 0).sum()
                >= np.maximum(before[ix] - 2.99, 0).sum()
            ):
                retry.add(i)
        if not retry:
            touched = {v[0] for i in active for v in blocks[i]}
            damaged = {
                n for n, _, _ in _degenerate_edges(q, SolverConfig().min_edge_mm, p)
            }
            damaged.update(k[0] for k in failures(q, touched) - initial)
            retry = {i for i in active if any(v[0] in damaged for v in blocks[i])}
        if not retry:
            if np.any((before <= 3) & (after > 3)):
                raise ValueError("Broke a predicted seam")
            return q, levels
        for i in retry:
            levels[i] += 1
