"""The 50-edit benchmark (E2/E3): five edit families applied to (pattern, graph) pairs and re-solved.

    make_edit_benchmark(patterns, n=50, seed=0) -> list[dict]
        patterns: list of (Pattern, ConstraintGraph) pairs, or of Patterns (graph = seam relations from stitches).
        Families, cycled in this order (a family is skipped for patterns that do not support it):
          lengthen_sleeve  dimension edit on a sleeve's first seam edge next to its hem (+5..30 mm)
          widen_hem        dimension edit on a non-sleeve hem edge (+5..25 mm)
          gather_ratio     constraint edit of a gather ratio (r + U(-0.1, 0.15), at least 1.15)
          body             body edit, every declared measurement scaled by U(0.97, 1.05) (needs `expr` dimensions)
          vertex           vertex edit of a stitched-edge endpoint by 3..12 mm in a random direction
        Items: {"id", "pattern": index, "family", "edit"}.
    run_benchmark(patterns, graphs, solver_fn, benchmark=None, n=50, seed=0, cfg=None) -> dict
        Every item is applied with `apply_edit(..., solver_fn=solver_fn)` (same edit preparation for all solvers).
        success: all hard constraints of the edited graph hold within RESIDUAL_TOL_MM, checked independently with
        `residuals()`, and a vertex edit leaves the pinned vertex where it was put (1e-6 mm).
        change: mean and max point displacement (vertices and control points) w.r.t. the pre-edit pattern,
        excluding the pinned vertex. runtime: wall clock of apply_edit.
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.constraints import RESIDUAL_TOL_MM, ConstraintGraph, seam_relations_from_stitches
from ..core.pattern import Pattern
from .constraints import is_hard
from .edit import apply_edit
from .engine import SolverConfig, SolveResult
from .solve import _evaluate, solve
from .variables import VarIndex

FAMILIES = ("lengthen_sleeve", "widen_hem", "gather_ratio", "body", "vertex")


def _pairs(patterns) -> List[Tuple[Pattern, ConstraintGraph]]:
    out = []
    for item in patterns:
        if isinstance(item, Pattern):
            out.append((item, seam_relations_from_stitches(item)))
        else:
            out.append((item[0], item[1]))
    return out


def _sleeve_edge(p: Pattern) -> Optional[Tuple[str, int]]:
    for name, pan in p.panels.items():
        if "sleeve" not in name.lower():
            continue
        n = pan.n_edges()
        for ei in range(n):
            if pan.roles[ei] == "seam" and (pan.roles[(ei - 1) % n] == "hem"):
                return (name, ei)
    return None


def _hem_edges(p: Pattern) -> List[Tuple[str, int]]:
    return [(name, ei) for name, pan in p.panels.items() if "sleeve" not in name.lower()
            for ei, r in enumerate(pan.roles) if r == "hem"]


def _stitched_vertices(p: Pattern) -> List[Tuple[str, int]]:
    out = set()
    for s in p.stitches:
        for pn, ei in (s.a, s.b):
            i, j = p.panels[pn].endpoints[ei]
            out |= {(pn, i), (pn, j)}
    return sorted(out)


def _make(family: str, k: int, p: Pattern, g: ConstraintGraph, rng: np.random.Generator) -> Optional[Dict[str, Any]]:
    if family == "lengthen_sleeve":
        ref = _sleeve_edge(p)
        if ref is None:
            return None
        L = p.edge(ref).length()
        name = f"bench_sleeve_{ref[0]}_{ref[1]}"
        return {"kind": "dimension", "quantity": name, "value": round(L + float(rng.uniform(5, 30)), 3),
                "define": {"kind": "edge_length", "refs": [list(ref)]}}
    if family == "widen_hem":
        hems = _hem_edges(p)
        if not hems:
            return None
        ref = hems[int(rng.integers(len(hems)))]
        L = p.edge(ref).length()
        existing = [q for q, Q in g.quantities.items() if Q.kind == "edge_length" and tuple(Q.refs[0]) == tuple(ref)]
        name = existing[0] if existing else f"bench_hem_{ref[0]}_{ref[1]}"
        e = {"kind": "dimension", "quantity": name, "value": round(L + float(rng.uniform(5, 25)), 3)}
        if not existing:
            e["define"] = {"kind": "edge_length", "refs": [list(ref)]}
        return e
    if family == "gather_ratio":
        gs = g.by_type("gather")
        if not gs:
            return None
        c = gs[int(rng.integers(len(gs)))]
        r = max(1.15, float(c.args["r"]) + float(rng.uniform(-0.1, 0.15)))
        return {"kind": "constraint", "id": c.id, "args": {"r": round(r, 4)}}
    if family == "body":
        meas = g.meta.get("measurements") or p.meta.get("body", {})
        if not meas or not any("expr" in c.args for c in g.by_type("dimension")):
            return None
        return {"kind": "body", "measurements": {k: round(v * float(rng.uniform(0.97, 1.05)), 2) for k, v in meas.items()}}
    if family == "vertex":
        vs = _stitched_vertices(p)
        if not vs:
            return None
        pn, vi = vs[int(rng.integers(len(vs)))]
        ang = float(rng.uniform(0, 2 * math.pi))
        r = float(rng.uniform(3, 12))
        xy = p.panels[pn].vertices[vi] + r * np.array([math.cos(ang), math.sin(ang)])
        return {"kind": "vertex", "panel": pn, "index": int(vi), "xy": [round(float(xy[0]), 4), round(float(xy[1]), 4)]}
    raise ValueError(family)


def make_edit_benchmark(patterns, n: int = 50, seed: int = 0) -> List[Dict[str, Any]]:
    pairs = _pairs(patterns)
    rng = np.random.default_rng(seed)
    items: List[Dict[str, Any]] = []
    k = 0
    attempts = 0
    while len(items) < n and attempts < 50 * n:
        family = FAMILIES[k % len(FAMILIES)]
        k += 1
        order = rng.permutation(len(pairs))
        for pi in order:
            attempts += 1
            p, g = pairs[int(pi)]
            e = _make(family, len(items), p, g, rng)
            if e is not None:
                items.append({"id": f"e{len(items):03d}", "pattern": int(pi), "family": family, "edit": e})
                break
        else:
            continue
    return items


def _change(before: Pattern, after: Pattern, exclude: Optional[Tuple[str, int]] = None) -> Tuple[float, float]:
    vb = VarIndex(before)
    Xb, Xa = vb.read_full(before), VarIndex(after).read_full(after)
    d = np.linalg.norm(Xa - Xb, axis=1)
    if exclude is not None:
        d[vb.vertex_slot(*exclude)] = 0.0
        d = np.delete(d, vb.vertex_slot(*exclude))
    return (float(d.mean()) if len(d) else 0.0, float(d.max()) if len(d) else 0.0)


def run_benchmark(patterns, graphs: Optional[Sequence[ConstraintGraph]] = None,
                  solver_fn: Optional[Callable[..., SolveResult]] = None, benchmark: Optional[List[Dict]] = None,
                  n: int = 50, seed: int = 0, cfg: Optional[SolverConfig] = None) -> Dict[str, Any]:
    if graphs is None:
        pairs = _pairs(patterns)
    else:
        pairs = list(zip(patterns, graphs))
    items = benchmark if benchmark is not None else make_edit_benchmark(pairs, n=n, seed=seed)
    solver_fn = solver_fn or solve
    rows = []
    for it in items:
        p, g = pairs[it["pattern"]]
        t0 = time.perf_counter()
        try:
            res = apply_edit(p, g, it["edit"], cfg, solver_fn=solver_fn)
            err = None
        except Exception as ex:  # a baseline crashing on an edit counts as a failure, not a crash of the harness
            res, err = None, f"{type(ex).__name__}: {ex}"
        dt = time.perf_counter() - t0
        if res is None:
            rows.append({"id": it["id"], "family": it["family"], "success": False, "error": err, "runtime_s": dt})
            continue
        r, mh, _ = _evaluate(res.pattern, res.graph)
        ok = mh < RESIDUAL_TOL_MM
        excl = None
        if it["edit"]["kind"] == "vertex":
            e = it["edit"]
            excl = (e["panel"], e["index"])
            ok = ok and float(np.linalg.norm(res.pattern.panels[e["panel"]].vertices[e["index"]] - np.asarray(e["xy"]))) < 1e-6
        mean_c, max_c = _change(p, res.pattern, excl)
        rows.append({"id": it["id"], "family": it["family"], "success": bool(ok), "max_residual_mm": mh,
                     "solver_converged": res.converged, "reason": res.reason, "mean_change_mm": mean_c,
                     "max_change_mm": max_c, "runtime_s": dt, "iterations": res.iterations})
    good = [r for r in rows if "max_change_mm" in r]
    summary = {
        "n": len(rows),
        "success_rate": float(np.mean([r["success"] for r in rows])) if rows else 0.0,
        "mean_change_mm": float(np.mean([r["mean_change_mm"] for r in good])) if good else float("nan"),
        "mean_max_change_mm": float(np.mean([r["max_change_mm"] for r in good])) if good else float("nan"),
        "mean_runtime_s": float(np.mean([r["runtime_s"] for r in rows])) if rows else 0.0,
        "median_runtime_s": float(np.median([r["runtime_s"] for r in rows])) if rows else 0.0,
        "max_runtime_s": float(np.max([r["runtime_s"] for r in rows])) if rows else 0.0,
        "by_family": {f: float(np.mean([r["success"] for r in rows if r["family"] == f]))
                      for f in FAMILIES if any(r["family"] == f for r in rows)},
    }
    return {"items": rows, "summary": summary}
