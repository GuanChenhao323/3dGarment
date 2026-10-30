"""T0 structure: panels form closed loops, stitch references exist, one stitch per edge, constraint graph
structure (CONVENTIONS.md §8.3). Returns True when the pattern is structurally usable for T1/T2."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from ..core.constraints import ConstraintGraph
from ..core.pattern import Pattern
from .config import CheckConfig
from .report import Report

L = "T0"


def check_t0(p: Pattern, rep: Report, cfg: CheckConfig, graph: Optional[ConstraintGraph] = None) -> bool:
    ok = True
    if not p.panels:
        rep.add(L, "no_panels", "fail", message="pattern has no panels")
        return False
    for name, pan in p.panels.items():
        ids = {"panel": name}
        if pan.n_edges() < 3:
            rep.add(L, "too_few_edges", "fail", ids, pan.n_edges(), 3, "", "panel loop needs >= 3 edges")
            ok = False
            continue
        if len(pan.endpoints) != pan.n_edges():
            rep.add(L, "edge_table", "fail", ids, message="endpoints and edges differ in length")
            ok = False
            continue
        if not pan.is_loop():
            rep.add(L, "open_loop", "fail", ids, message="edges do not form a closed loop")
            ok = False
            continue
        if not np.all(np.isfinite(pan.vertices)):
            rep.add(L, "non_finite", "fail", ids, message="NaN/inf vertex coordinates")
            ok = False
            continue
        if any(not (0 <= i < len(pan.vertices) and 0 <= j < len(pan.vertices)) for i, j in pan.endpoints):
            rep.add(L, "bad_vertex_ref", "fail", ids, message="edge endpoint index out of range")
            ok = False
            continue
        rep.add(L, "loop", "pass", ids)
    if not p.stitches and len(p.panels) > 1:
        rep.add(L, "no_stitches", "fail", message="multi-panel pattern without stitches (missing-information policy: reject)")
        ok = False
    seen: Dict[Tuple[str, int], int] = {}
    pairs = set()
    for k, s in enumerate(p.stitches):
        bad = False
        for side in (s.a, s.b):
            pn, ei = side
            if pn not in p.panels or not (0 <= int(ei) < p.panels[pn].n_edges()):
                rep.add(L, "bad_stitch_ref", "fail", {"stitch": k, "ref": list(side)}, message="stitch references a missing panel/edge")
                ok = False
                bad = True
                continue
            seen[(pn, int(ei))] = seen.get((pn, int(ei)), 0) + 1
        if bad:
            continue
        if tuple(s.a) == tuple(s.b):
            rep.add(L, "self_stitch", "fail", {"stitch": k}, message="edge stitched to itself")
            ok = False
        key = tuple(sorted([tuple(s.a), tuple(s.b)]))
        if key in pairs:
            rep.add(L, "duplicate_stitch", "fail", {"stitch": k}, message="same edge pair stitched twice")
            ok = False
        pairs.add(key)
    for ref, cnt in seen.items():
        if cnt > 1:
            rep.add(L, "multi_stitch_edge", "warn", {"panel": ref[0], "edge": ref[1]}, cnt, 1, "",
                    "edge takes part in more than one stitch (multi-layer seam?)")
    if graph is not None:
        _check_graph(p, rep, graph)
    return ok


def _check_graph(p: Pattern, rep: Report, graph: ConstraintGraph) -> None:
    problems = graph.validate_against(p)
    stitch_missing = [q for q in problems if "has no seam relation" in q]
    other = [q for q in problems if q not in stitch_missing]
    for q in stitch_missing:
        k = int(q.split()[1])
        s = p.stitches[k]
        rep.add(L, "seam_relation_missing", "fail", {"stitch": k, "panels": [s.a[0], s.b[0]], "edges": [s.a[1], s.b[1]]},
                message="stitch carries no seam relation (schema rule §8.3); T2 scores it as plain + intent_missing")
    for q in other:
        rep.add(L, "graph_structure", "fail", {"problem": q}, message=q)
    stitch_pairs = {frozenset([tuple(s.a), tuple(s.b)]) for s in p.stitches}
    for c in graph.by_type("seam_equal", "ease", "gather"):
        if frozenset([tuple(c.args["a"]), tuple(c.args["b"])]) not in stitch_pairs:
            rep.add(L, "relation_without_stitch", "warn", {"constraint": c.id, "a": list(c.args["a"]), "b": list(c.args["b"])},
                    message="seam relation does not correspond to any stitch")
    if not problems:
        rep.add(L, "graph_structure", "pass", {"n_constraints": len(graph.constraints)})
