"""Self-consistency of a harvested constraint graph against the stored pattern geometry.

    check_consistency(pattern, graph, tol_mm=0.5) -> dict

Every constraint is evaluated on the pattern as stored (no solving):
    seam_equal  |L(a) - L(b)|
    ease        max(0, L(b) - L(a), L(a) - (1 + r_max) L(b))           (a = long side)
    gather      |L(a) - r L(b)|
    mirror      symmetric max nearest-neighbour distance between panel_b's vertices + edge midpoints and the
                reflection of panel_a's about the axis (in panel_a's frame); inf if edge counts differ
    dart        |L(leg1) - L(leg2)|; inf if the apex is not the shared vertex of both legs
    dimension   |measure(quantity) - value|  (edge_length / seam_length / vertex_distance / panel_width|height)
    others      status 'skip' (annotations / compile-time relations)
Residuals in mm. `coverage` = fraction of stitches that carry a seam relation (any provenance),
`coverage_harvested` = fraction whose relation has provenance 'harvested'.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from ..core.constraints import ConstraintGraph, Constraint
from . import HARVEST_VERSION


def _len(pattern, ref) -> float:
    return float(pattern.edge(tuple(ref)).length())


def _reflect(P: np.ndarray, point, direction) -> np.ndarray:
    p = np.asarray(point, float)
    d = np.asarray(direction, float)
    d = d / max(np.linalg.norm(d), 1e-12)
    rel = P - p
    along = rel @ d
    return p + 2.0 * np.outer(along, d) - rel


def _panel_points(panel, scale_axis=None) -> np.ndarray:
    mids = [e.point(0.5) for e in panel.edges]
    return np.vstack([panel.vertices, np.asarray(mids)]) if mids else panel.vertices


def _sym_nn(A: np.ndarray, B: np.ndarray) -> float:
    D = np.linalg.norm(A[:, None, :] - B[None, :, :], axis=2)
    return float(max(D.min(axis=1).max(), D.min(axis=0).max()))


def _quantity(pattern, graph: ConstraintGraph, name: str) -> float:
    q = graph.quantities[name]
    if q.kind in ("edge_length", "seam_length"):
        return float(sum(_len(pattern, r) for r in q.refs))
    if q.kind == "vertex_distance":
        (p1, v1), (p2, v2) = q.refs[:2]
        return float(np.linalg.norm(pattern.panels[p1].vertices[int(v1)] - pattern.panels[p2].vertices[int(v2)]))
    if q.kind in ("panel_width", "panel_height"):
        ref = q.refs[0]
        pn = ref if isinstance(ref, str) else ref[0]
        w, h = pattern.panels[pn].bbox()
        return float(w if q.kind == "panel_width" else h)
    raise KeyError(f"unknown quantity kind {q.kind}")


def residual(pattern, graph: ConstraintGraph, c: Constraint) -> Tuple[float, Dict[str, Any]]:
    """(residual_mm, detail). Raises KeyError/IndexError for dangling references."""
    a = c.args
    t = c.type
    if t == "seam_equal":
        La, Lb = _len(pattern, a["a"]), _len(pattern, a["b"])
        return abs(La - Lb), {"len_a": La, "len_b": Lb}
    if t == "ease":
        La, Lb, r = _len(pattern, a["a"]), _len(pattern, a["b"]), float(a["r_max"])
        return max(0.0, Lb - La, La - (1.0 + r) * Lb), {"len_a": La, "len_b": Lb, "ratio": La / max(Lb, 1e-9)}
    if t == "gather":
        La, Lb, r = _len(pattern, a["a"]), _len(pattern, a["b"]), float(a["r"])
        return abs(La - r * Lb), {"len_a": La, "len_b": Lb, "ratio": La / max(Lb, 1e-9)}
    if t == "mirror":
        pa, pb = pattern.panels[a["panel_a"]], pattern.panels[a["panel_b"]]
        if pa.n_edges() != pb.n_edges():
            return math.inf, {"reason": "edge counts differ"}
        A = _reflect(_panel_points(pa), a["axis"]["point"], a["axis"]["dir"])
        B = _panel_points(pb)
        return _sym_nn(A, B), {"n_points": int(len(B))}
    if t == "dart":
        pn, i1 = a["leg1"]
        pn2, i2 = a["leg2"]
        L1, L2 = _len(pattern, a["leg1"]), _len(pattern, a["leg2"])
        apn, av = a["apex"]
        p = pattern.panels[pn]
        shared = set(p.endpoints[int(i1)]) & set(p.endpoints[int(i2)])
        if pn != pn2 or apn != pn or int(av) not in shared:
            return math.inf, {"reason": "apex is not the shared vertex of the legs", "len1": L1, "len2": L2}
        return abs(L1 - L2), {"len1": L1, "len2": L2}
    if t == "dimension":
        m = _quantity(pattern, graph, a["quantity"])
        return abs(m - float(a["value"])), {"measured": m, "value": float(a["value"])}
    raise NotImplementedError(t)


EVALUATED = ("seam_equal", "ease", "gather", "mirror", "dart", "dimension")


def check_consistency(pattern, graph: ConstraintGraph, tol_mm: float = 0.5) -> Dict[str, Any]:
    items: List[Dict[str, Any]] = []
    by_type: Dict[str, Dict[str, Any]] = {}
    for c in graph.constraints:
        it: Dict[str, Any] = {"id": c.id, "type": c.type, "provenance": c.provenance}
        if c.type not in EVALUATED:
            it.update(status="skip", residual_mm=None, passed=None)
        else:
            try:
                r, detail = residual(pattern, graph, c)
                ok = bool(r <= tol_mm)
                it.update(residual_mm=(None if math.isinf(r) else round(r, 6)), passed=ok,
                          status="pass" if ok else "fail", detail=detail)
                if math.isinf(r):
                    it["residual_mm"] = "inf"
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                it.update(status="fail", residual_mm="inf", passed=False, detail={"error": f"{type(exc).__name__}: {exc}"})
        items.append(it)
        bt = by_type.setdefault(c.type, {"n": 0, "pass": 0, "fail": 0, "skip": 0, "max_residual_mm": 0.0})
        bt["n"] += 1
        bt[it["status"]] += 1
        r = it.get("residual_mm")
        if r == "inf":
            bt["max_residual_mm"] = "inf"
        elif isinstance(r, float) and bt["max_residual_mm"] != "inf":
            bt["max_residual_mm"] = max(bt["max_residual_mm"], r)

    n_st = len(pattern.stitches)
    cov = cov_h = 0
    for s in pattern.stitches:
        rel = graph.seam_relation_for_stitch(s.a, s.b)
        if rel is not None:
            cov += 1
            cov_h += rel.provenance == "harvested"
    finite = [it["residual_mm"] for it in items if isinstance(it.get("residual_mm"), float)]
    n_fail = sum(it["status"] == "fail" for it in items)
    problems = graph.validate_against(pattern)
    return {
        "harvest_version": HARVEST_VERSION, "tol_mm": tol_mm,
        "n_constraints": len(items), "n_pass": sum(it["status"] == "pass" for it in items),
        "n_fail": n_fail, "n_skip": sum(it["status"] == "skip" for it in items),
        "all_pass": n_fail == 0, "structurally_valid": not problems, "structural_problems": problems,
        "max_residual_mm": ("inf" if any(it.get("residual_mm") == "inf" for it in items) else (max(finite) if finite else 0.0)),
        "coverage": (cov / n_st) if n_st else 1.0, "coverage_harvested": (cov_h / n_st) if n_st else 1.0,
        "n_stitches": n_st, "by_type": by_type, "per_constraint": items,
        "failed_ids": [it["id"] for it in items if it["status"] == "fail"],
    }
