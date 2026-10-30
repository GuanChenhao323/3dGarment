"""Generator metrics: constraint precision / recall / F1 per type, and a cheap geometry delta.

The full fidelity metrics (Hungarian 2D IoU / Chamfer, stitch F1, 3D Chamfer) live in `sewable.eval.metrics`;
these are the quick numbers used during training (periodic eval) and in the E0 pilot go/no-go.

Matching rules (one-to-one, maximum matching per type; panel names of the prediction can be mapped to the
ground truth with `panel_map`, e.g. from a Hungarian panel matching):
    seam_equal   unordered {a, b}
    ease         ordered (a, b) (the long side is declared as a) and |r_max - r_max_gt| <= ease_tol
    gather       ordered (a, b) and |r - r_gt| <= gather_tol
    mirror       unordered {panel_a, panel_b} (axis not compared: its frame depends on the direction)
    dart         unordered {leg1, leg2} and equal apex
    dimension    same quantity name and |value - gt| <= max(value_tol_mm, value_rel_tol * |gt|)
    tangent      (panel, vertex)
    notch_pair   unordered {(a, s), (b, t)} with fractions within frac_tol
    grain        same panel, direction within angle_tol_deg
    fold         (panel, edge)
Predicted constraints with provenance `derived` or `configured` are never counted as predictions (§8.2).
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from ..core.constraints import ALL_TYPES, Constraint, ConstraintGraph

DEFAULT_TOL = {"ease_tol": 0.02, "gather_tol": 0.10, "frac_tol": 0.05, "value_tol_mm": 10.0,
               "value_rel_tol": 0.05, "angle_tol_deg": 5.0}


def _map_ref(ref, pm: Dict[str, str]):
    return (pm.get(ref[0], ref[0]), int(ref[1]))


def _mapped(c: Constraint, pm: Dict[str, str]) -> Dict[str, Any]:
    a = dict(c.args)
    for k in ("a", "b", "leg1", "leg2", "apex"):
        if k in a:
            a[k] = _map_ref(a[k], pm)
    for k in ("panel", "panel_a", "panel_b"):
        if k in a:
            a[k] = pm.get(a[k], a[k])
    return a


def _match(t: str, p: Dict[str, Any], g: Dict[str, Any], tol: Dict[str, float], directed: bool) -> bool:
    try:
        if t == "seam_equal":
            return {tuple(p["a"]), tuple(p["b"])} == {tuple(g["a"]), tuple(g["b"])}
        if t in ("ease", "gather"):
            if directed:
                same = (tuple(p["a"]), tuple(p["b"])) == (tuple(g["a"]), tuple(g["b"]))
            else:
                same = {tuple(p["a"]), tuple(p["b"])} == {tuple(g["a"]), tuple(g["b"])}
            key, tk = ("r_max", "ease_tol") if t == "ease" else ("r", "gather_tol")
            return same and abs(float(p[key]) - float(g[key])) <= tol[tk] + 1e-9
        if t == "mirror":
            return {p["panel_a"], p["panel_b"]} == {g["panel_a"], g["panel_b"]}
        if t == "dart":
            return {tuple(p["leg1"]), tuple(p["leg2"])} == {tuple(g["leg1"]), tuple(g["leg2"])} and \
                tuple(p["apex"]) == tuple(g["apex"])
        if t == "dimension":
            if p["quantity"] != g["quantity"]:
                return False
            gv = float(g["value"])
            return abs(float(p["value"]) - gv) <= max(tol["value_tol_mm"], tol["value_rel_tol"] * abs(gv)) + 1e-9
        if t == "tangent":
            return p["panel"] == g["panel"] and int(p["vertex"]) == int(g["vertex"])
        if t == "notch_pair":
            ft = tol["frac_tol"] + 1e-9
            pa, pb = (tuple(p["a"]), float(p["s"])), (tuple(p["b"]), float(p["t"]))
            ga, gb = (tuple(g["a"]), float(g["s"])), (tuple(g["b"]), float(g["t"]))

            def same(x, y):
                return x[0] == y[0] and abs(x[1] - y[1]) <= ft
            return (same(pa, ga) and same(pb, gb)) or (same(pa, gb) and same(pb, ga))
        if t == "grain":
            if p["panel"] != g["panel"]:
                return False
            u, v = np.asarray(p["dir"], float), np.asarray(g["dir"], float)
            c = float(u @ v) / max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-12)
            return math.degrees(math.acos(max(-1.0, min(1.0, c)))) <= tol["angle_tol_deg"] + 1e-9
        if t == "fold":
            return p["panel"] == g["panel"] and int(p["edge"]) == int(g["edge"])
    except (KeyError, TypeError, ValueError):
        return False
    return False


def _max_matching(M: np.ndarray) -> List[Tuple[int, int]]:
    """Maximum bipartite matching on a boolean compatibility matrix."""
    if M.size == 0 or not M.any():
        return []
    from scipy.optimize import linear_sum_assignment
    rows, cols = linear_sum_assignment(np.where(M, 0.0, 1.0))
    return [(int(r), int(c)) for r, c in zip(rows, cols) if M[r, c]]


def _prf(tp: int, n_pred: int, n_gt: int) -> Dict[str, float]:
    p = tp / n_pred if n_pred else 1.0
    r = tp / n_gt if n_gt else 1.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"tp": tp, "n_pred": n_pred, "n_gt": n_gt, "precision": p, "recall": r, "f1": f}


def constraint_pr(pred: ConstraintGraph, gt: ConstraintGraph, *, panel_map: Optional[Dict[str, str]] = None,
                  types: Iterable[str] = ALL_TYPES, directed: bool = True, pred_pattern=None,
                  check_solvable: bool = False, **tol_kw) -> Dict[str, Any]:
    """Per-type and overall precision / recall / F1 of a predicted constraint graph against ground truth.

    Returns {"per_type": {type: {tp, n_pred, n_gt, precision, recall, f1}}, "overall": micro-averaged (its keys are
    also copied to the top level),
    "macro": mean over types present in pred or gt, "matches": [(pred_id, gt_id)], "excluded_pred": n,
    "solvable": bool | None, "solvable_note": str}.
    `solvable` is a placeholder: it is filled only when `check_solvable` and `pred_pattern` are given and
    `sewable.solver` is importable (late import; the solver is developed in parallel).
    """
    tol = dict(DEFAULT_TOL)
    tol.update({k: float(v) for k, v in tol_kw.items() if k in DEFAULT_TOL})
    pm = panel_map or {}
    types = tuple(types)
    preds = [c for c in pred.constraints if c.provenance not in ("derived", "configured")]
    excluded = len(pred.constraints) - len(preds)
    per_type: Dict[str, Dict[str, float]] = {}
    matches: List[Tuple[Optional[str], Optional[str]]] = []
    TP = NP = NG = 0
    for t in types:
        P = [c for c in preds if c.type == t]
        G = [c for c in gt.constraints if c.type == t]
        if not P and not G:
            continue
        Pa = [_mapped(c, pm) for c in P]
        Ga = [dict(c.args) for c in G]
        M = np.zeros((len(P), len(G)), dtype=bool)
        for i, pa in enumerate(Pa):
            for j, ga in enumerate(Ga):
                M[i, j] = _match(t, pa, ga, tol, directed)
        mm = _max_matching(M)
        matches.extend((P[i].id, G[j].id) for i, j in mm)
        per_type[t] = _prf(len(mm), len(P), len(G))
        TP, NP, NG = TP + len(mm), NP + len(P), NG + len(G)
    overall = _prf(TP, NP, NG)
    if per_type:
        macro = {k: float(np.mean([v[k] for v in per_type.values()])) for k in ("precision", "recall", "f1")}
    else:
        macro = {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    out: Dict[str, Any] = {"per_type": per_type, "overall": overall, "macro": macro, "matches": matches,
                           "excluded_pred": excluded, "solvable": None,
                           "solvable_note": "not evaluated (pass pred_pattern and check_solvable=True)"}
    out.update(overall)   # micro tp/n_pred/n_gt/precision/recall/f1 also at top level (eval.protocols reads them)
    if check_solvable and pred_pattern is not None:
        out["solvable"], out["solvable_note"] = solvability(pred_pattern, pred)
    return out


def solvability(pattern, graph) -> Tuple[Optional[bool], str]:
    """(converged flag, note) from `sewable.solver.solve` when importable, else (None, reason)."""
    try:
        from sewable.solver import solve  # late import: built in parallel
    except Exception as e:  # noqa: BLE001
        return None, f"solver unavailable ({type(e).__name__})"
    try:
        res = solve(pattern, graph)
        return bool(res.converged), f"max_residual_mm={getattr(res, 'max_residual_mm', float('nan')):.3g}"
    except Exception as e:  # noqa: BLE001
        return False, f"solver error {type(e).__name__}: {e}"


def aggregate_pr(results: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Pool per-garment `constraint_pr` results (sums tp / n_pred / n_gt, then recomputes P/R/F1)."""
    acc: Dict[str, List[int]] = {}
    tot = [0, 0, 0]
    n = 0
    for r in results:
        n += 1
        for t, v in r["per_type"].items():
            a = acc.setdefault(t, [0, 0, 0])
            a[0] += v["tp"]
            a[1] += v["n_pred"]
            a[2] += v["n_gt"]
        o = r["overall"]
        tot = [tot[0] + o["tp"], tot[1] + o["n_pred"], tot[2] + o["n_gt"]]
    return {"n_garments": n, "per_type": {t: _prf(*v) for t, v in acc.items()}, "overall": _prf(*tot)}


# ---------------------------------------------------------------------------------------------
# geometry delta
# ---------------------------------------------------------------------------------------------
def _resample(poly: np.ndarray, n: int) -> np.ndarray:
    P = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] <= 0:
        return np.repeat(poly[:1], n, axis=0)
    q = np.linspace(0.0, s[-1], n, endpoint=False)
    return np.stack([np.interp(q, s, P[:, 0]), np.interp(q, s, P[:, 1])], axis=1)


def _cyclic_rms(A: np.ndarray, B: np.ndarray) -> float:
    best = math.inf
    for k in range(len(B)):
        d = A - np.roll(B, -k, axis=0)
        best = min(best, float(np.sqrt(np.mean(np.sum(d * d, axis=1)))))
    return best


def _panel_rms(pa, pb, n_samples: int) -> float:
    try:
        Va = np.asarray([pa.vertices[i] for i, _ in pa.endpoints])
        Vb = np.asarray([pb.vertices[i] for i, _ in pb.endpoints])
    except (IndexError, ValueError):
        Va, Vb = pa.vertices, pb.vertices
    if len(Va) == len(Vb):
        return _cyclic_rms(Va, Vb)
    return _cyclic_rms(_resample(pa.outline(1.0), n_samples), _resample(pb.outline(1.0), n_samples))


def geometry_delta(pred_pattern, gt_pattern, n_samples: int = 64) -> Dict[str, Any]:
    """Per-panel vertex RMS (mm) after matching panels by name, then Hungarian on relative area difference.
    Equal vertex counts compare the vertices (best cyclic shift); otherwise arc-length resampled outlines."""
    from scipy.optimize import linear_sum_assignment

    pairs: Dict[str, str] = {n: n for n in pred_pattern.panels if n in gt_pattern.panels}
    rest_p = [n for n in pred_pattern.panels if n not in pairs]
    rest_g = [n for n in gt_pattern.panels if n not in pairs.values()]
    if rest_p and rest_g:
        def area(p):
            try:
                return abs(p.area())
            except Exception:  # noqa: BLE001
                return 0.0
        ap = np.array([area(pred_pattern.panels[n]) for n in rest_p])
        ag = np.array([area(gt_pattern.panels[n]) for n in rest_g])
        C = np.abs(ap[:, None] - ag[None, :]) / np.maximum(np.maximum(ap[:, None], ag[None, :]), 1e-9)
        r, c = linear_sum_assignment(C)
        for i, j in zip(r, c):
            pairs[rest_p[i]] = rest_g[j]
    per_panel = {}
    for p, g in pairs.items():
        try:
            per_panel[p] = {"gt": g, "rms_mm": _panel_rms(pred_pattern.panels[p], gt_pattern.panels[g], n_samples)}
        except Exception as e:  # noqa: BLE001 - degenerate predicted panels
            per_panel[p] = {"gt": g, "rms_mm": float("nan"), "error": str(e)}
    vals = [v["rms_mm"] for v in per_panel.values() if math.isfinite(v["rms_mm"])]
    return {"per_panel": per_panel, "mean_rms_mm": float(np.mean(vals)) if vals else float("nan"),
            "panel_map": {p: v["gt"] for p, v in per_panel.items()},
            "unmatched_pred": [n for n in pred_pattern.panels if n not in pairs],
            "unmatched_gt": [n for n in gt_pattern.panels if n not in pairs.values()],
            "panel_count_pred": len(pred_pattern.panels), "panel_count_gt": len(gt_pattern.panels)}
