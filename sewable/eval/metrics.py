"""Fidelity metrics for sewing patterns (R5, E1 fidelity axis).

All lengths are mm (CONVENTIONS.md §1). Panels of two patterns live in unrelated 2D frames (GarmentCode keeps a
panel-local frame whose origin is arbitrary, tensor formats start every panel at the origin), so every 2D
comparison is made after **centroid alignment** of the two outlines unless ``align="none"`` is requested.

Definitions
-----------
* Panel matching: Hungarian assignment (``scipy.optimize.linear_sum_assignment``) on the cost
  C[i, j] = centroid-aligned symmetric Chamfer distance between the boundary samples of pred panel i and gt panel j.
  Panel names are ignored, so a permuted or renamed panel list is handled.
* 2D IoU of a matched pair: area(A ∩ B) / area(A ∪ B) of the aligned sew-line polygons, computed by exact
  even–odd scanline rasterisation on a common grid of ``res_mm`` cells (no shapely; error O(res · perimeter)).
  Unmatched gt panels count IoU 0 in ``iou_mean`` (over gt panels); ``iou_matched_mean`` averages matched pairs.
* 2D Chamfer (mm): 0.5 · (mean_a min_b |a-b| + mean_b min_a |a-b|) over boundary points resampled every
  ``sample_mm`` along arc length. Reported per matched pair and averaged.
* Panel count accuracy: 1 if #pred panels == #gt panels else 0 (AIpparel's "#Panel Accuracy" per pattern).
* Edge count accuracy: (#matched pairs with equal edge counts) / #gt panels (AIpparel's "#Edge Accuracy" is
  defined on correctly predicted panels; ours is the stricter per-gt-panel variant, ``edge_count_acc_matched``
  gives the per-matched-pair rate).
* Stitch F1: edges inside each matched panel pair are matched by Hungarian assignment on centroid-aligned edge
  Chamfer; a predicted stitch is a true positive when both its edges map to the two edges of a gt stitch
  (unordered pair, flip ignored).
* 3D Chamfer: symmetric mean nearest-neighbour distance between two point sets (``scipy.spatial.cKDTree``).
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from sewable.core import Pattern, Panel

__all__ = ["panel_iou_cd", "stitch_f1", "chamfer_3d", "chamfer_2d", "polygon_iou", "coverage",
           "panel_outline", "resample_closed", "match_panels", "match_edges", "evaluate_pair"]

UNMATCHED_COST = 1e9


# ----------------------------------------------------------------------------------------------------------
# polygon helpers
# ----------------------------------------------------------------------------------------------------------
def panel_outline(panel: Panel, tol: float = 0.1) -> np.ndarray:
    """Closed sew-line polygon (N,2) without the repeated first point. Degenerate panels give their vertices."""
    try:
        poly = panel.outline(tol)
    except Exception:  # broken edge geometry in a baseline output: fall back to the vertex loop
        poly = np.asarray(panel.vertices, dtype=float)
    return np.asarray(poly, dtype=float)


def polygon_centroid(poly: np.ndarray) -> np.ndarray:
    """Area centroid of a closed polygon; mean of the points when the area vanishes."""
    x, y = poly[:, 0], poly[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    cr = x * yn - xn * y
    a = 0.5 * cr.sum()
    if abs(a) < 1e-9:
        return poly.mean(axis=0)
    cx = ((x + xn) * cr).sum() / (6.0 * a)
    cy = ((y + yn) * cr).sum() / (6.0 * a)
    return np.array([cx, cy])


def resample_closed(poly: np.ndarray, spacing: float = 2.0, min_n: int = 32, max_n: int = 4000) -> np.ndarray:
    """Points every ``spacing`` mm of arc length along a closed polygon (deterministic, starts at poly[0])."""
    P = np.vstack([poly, poly[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    L = float(seg.sum())
    if L < 1e-9:
        return poly[:1].copy()
    n = int(min(max(math.ceil(L / spacing), min_n), max_n))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0.0, L, n, endpoint=False)
    x = np.interp(t, s, P[:, 0])
    y = np.interp(t, s, P[:, 1])
    return np.column_stack([x, y])


def chamfer_2d(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric mean nearest-neighbour distance between two 2D point sets (mm)."""
    if len(a) == 0 or len(b) == 0:
        return float("inf")
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    return 0.5 * (float(np.mean(da)) + float(np.mean(db)))


def _scanline_mask(poly: np.ndarray, x0: float, y0: float, res: float, nx: int, ny: int) -> np.ndarray:
    """Even–odd fill of ``poly`` on an (ny, nx) grid of cell centres x0+(c+.5)res, y0+(r+.5)res."""
    mask = np.zeros((ny, nx), dtype=bool)
    if len(poly) < 3:
        return mask
    xa, ya = poly[:, 0], poly[:, 1]
    xb, yb = np.roll(xa, -1), np.roll(ya, -1)
    keep = np.abs(yb - ya) > 1e-12
    xa, ya, xb, yb = xa[keep], ya[keep], xb[keep], yb[keep]
    yc = y0 + (np.arange(ny) + 0.5) * res
    xc = x0 + (np.arange(nx) + 0.5) * res
    Y = yc[:, None]
    cond = ((ya <= Y) & (yb > Y)) | ((yb <= Y) & (ya > Y))
    with np.errstate(divide="ignore", invalid="ignore"):
        X = xa + (Y - ya) * (xb - xa) / (yb - ya)
    for r in range(ny):
        xs = np.sort(X[r, cond[r]])
        for k in range(0, len(xs) - 1, 2):
            s = np.searchsorted(xc, xs[k], "left")
            e = np.searchsorted(xc, xs[k + 1], "left")
            mask[r, s:e] = True
    return mask


def polygon_iou(a: np.ndarray, b: np.ndarray, res_mm: float = 2.0, max_cells: int = 4_000_000) -> float:
    """IoU of two closed polygons (already in a common frame) by scanline rasterisation."""
    lo = np.minimum(a.min(axis=0), b.min(axis=0)) - res_mm
    hi = np.maximum(a.max(axis=0), b.max(axis=0)) + res_mm
    ext = hi - lo
    res = float(res_mm)
    if (ext[0] / res) * (ext[1] / res) > max_cells:
        res = math.sqrt(ext[0] * ext[1] / max_cells)
    nx, ny = int(math.ceil(ext[0] / res)), int(math.ceil(ext[1] / res))
    ma = _scanline_mask(a, lo[0], lo[1], res, nx, ny)
    mb = _scanline_mask(b, lo[0], lo[1], res, nx, ny)
    union = np.count_nonzero(ma | mb)
    if union == 0:
        return 0.0
    return float(np.count_nonzero(ma & mb)) / float(union)


# ----------------------------------------------------------------------------------------------------------
# panel matching
# ----------------------------------------------------------------------------------------------------------
class _PanelGeom:
    __slots__ = ("name", "poly", "centroid", "samples", "n_edges")

    def __init__(self, panel: Panel, sample_mm: float, align: str):
        self.name = panel.name
        poly = panel_outline(panel)
        self.centroid = polygon_centroid(poly) if align == "centroid" else np.zeros(2)
        self.poly = poly - self.centroid
        self.samples = resample_closed(self.poly, sample_mm)
        self.n_edges = panel.n_edges()


def _geoms(p: Pattern, sample_mm: float, align: str) -> List[_PanelGeom]:
    return [_PanelGeom(pan, sample_mm, align) for pan in p.panels.values()]


def match_panels(pred: Pattern, gt: Pattern, sample_mm: float = 2.0, align: str = "centroid",
                 max_cost_mm: Optional[float] = None) -> Dict[str, Any]:
    """Hungarian matching of pred to gt panels on centroid-aligned Chamfer cost.

    Returns {"pairs": [(pred_name, gt_name, cost_mm)], "unmatched_pred": [...], "unmatched_gt": [...]}.
    A pair whose cost exceeds ``max_cost_mm`` is dropped (both panels become unmatched)."""
    gp, gg = _geoms(pred, sample_mm, align), _geoms(gt, sample_mm, align)
    return _match_geoms(gp, gg, max_cost_mm)


def _match_geoms(gp: List[_PanelGeom], gg: List[_PanelGeom], max_cost_mm: Optional[float]) -> Dict[str, Any]:
    pairs: List[Tuple[str, str, float]] = []
    if gp and gg:
        C = np.array([[chamfer_2d(a.samples, b.samples) for b in gg] for a in gp])
        C = np.where(np.isfinite(C), C, UNMATCHED_COST)
        ri, ci = linear_sum_assignment(C)
        for i, j in zip(ri, ci):
            c = float(C[i, j])
            if max_cost_mm is not None and c > max_cost_mm:
                continue
            pairs.append((gp[i].name, gg[j].name, c))
    mp = {a for a, _, _ in pairs}
    mg = {b for _, b, _ in pairs}
    return {"pairs": pairs, "unmatched_pred": [g.name for g in gp if g.name not in mp],
            "unmatched_gt": [g.name for g in gg if g.name not in mg]}


def panel_iou_cd(pred: Pattern, gt: Pattern, res_mm: float = 2.0, sample_mm: float = 2.0, align: str = "centroid",
                 max_cost_mm: Optional[float] = None) -> Dict[str, Any]:
    """Hungarian-matched per-panel 2D IoU and Chamfer (mm), panel and edge count accuracy.

    Returns a dict with ``iou_mean`` (over gt panels, unmatched = 0), ``iou_matched_mean``, ``cd_mm_mean``
    (matched pairs), ``panel_count_acc``, ``edge_count_acc``, ``edge_count_acc_matched``, ``per_panel`` rows,
    and the ``matching`` (reusable by :func:`stitch_f1`)."""
    gp, gg = _geoms(pred, sample_mm, align), _geoms(gt, sample_mm, align)
    m = _match_geoms(gp, gg, max_cost_mm)
    by_p = {g.name: g for g in gp}
    by_g = {g.name: g for g in gg}
    rows = []
    for pn, gn, cost in m["pairs"]:
        a, b = by_p[pn], by_g[gn]
        iou = polygon_iou(a.poly, b.poly, res_mm)
        rows.append({"pred": pn, "gt": gn, "iou": iou, "cd_mm": cost,
                     "n_edges_pred": a.n_edges, "n_edges_gt": b.n_edges, "edge_count_ok": a.n_edges == b.n_edges})
    n_gt, n_pred = len(gg), len(gp)
    iou_sum = sum(r["iou"] for r in rows)
    out = {
        "n_pred": n_pred, "n_gt": n_gt, "n_matched": len(rows),
        "iou_mean": iou_sum / n_gt if n_gt else float("nan"),
        "iou_matched_mean": iou_sum / len(rows) if rows else float("nan"),
        "cd_mm_mean": float(np.mean([r["cd_mm"] for r in rows])) if rows else float("nan"),
        "cd_mm_max": float(np.max([r["cd_mm"] for r in rows])) if rows else float("nan"),
        "panel_count_acc": float(n_pred == n_gt),
        "edge_count_acc": (sum(r["edge_count_ok"] for r in rows) / n_gt) if n_gt else float("nan"),
        "edge_count_acc_matched": (sum(r["edge_count_ok"] for r in rows) / len(rows)) if rows else float("nan"),
        "per_panel": rows, "matching": m, "align": align, "res_mm": res_mm, "sample_mm": sample_mm,
    }
    return out


# ----------------------------------------------------------------------------------------------------------
# stitch F1
# ----------------------------------------------------------------------------------------------------------
def _edge_samples(panel: Panel, centroid: np.ndarray, n: int = 16) -> List[np.ndarray]:
    ts = np.linspace(0.0, 1.0, n)
    out = []
    for e in panel.edges:
        try:
            pts = np.vstack([np.asarray(e.point(float(t)), dtype=float).reshape(2) for t in ts])
        except Exception:
            pts = np.vstack([e.start, e.end])
        out.append(pts - centroid)
    return out


def match_edges(pp: Panel, gp: Panel, align: str = "centroid", max_cost_mm: Optional[float] = None) -> Dict[int, int]:
    """Hungarian matching of the edges of two matched panels. Returns {pred_edge_index: gt_edge_index}."""
    cp = polygon_centroid(panel_outline(pp)) if align == "centroid" else np.zeros(2)
    cg = polygon_centroid(panel_outline(gp)) if align == "centroid" else np.zeros(2)
    ep, eg = _edge_samples(pp, cp), _edge_samples(gp, cg)
    if not ep or not eg:
        return {}
    C = np.array([[chamfer_2d(a, b) for b in eg] for a in ep])
    ri, ci = linear_sum_assignment(C)
    return {int(i): int(j) for i, j in zip(ri, ci) if max_cost_mm is None or C[i, j] <= max_cost_mm}


def stitch_f1(pred: Pattern, gt: Pattern, matching: Optional[Dict[str, Any]] = None, align: str = "centroid",
              edge_max_cost_mm: Optional[float] = None) -> Dict[str, Any]:
    """Precision / recall / F1 of stitches on matched panels (unordered edge pairs, flip ignored).

    ``matching`` may be the dict returned by :func:`panel_iou_cd` (or its ``["matching"]``) to reuse the panel
    assignment. Stitches touching an unmatched panel or edge are false positives / false negatives."""
    if matching is None:
        matching = match_panels(pred, gt, align=align)
    elif "matching" in matching:
        matching = matching["matching"]
    emap: Dict[Tuple[str, int], Tuple[str, int]] = {}
    for pn, gn, _ in matching["pairs"]:
        for ei, gj in match_edges(pred.panels[pn], gt.panels[gn], align, edge_max_cost_mm).items():
            emap[(pn, ei)] = (gn, gj)

    def key(x, y):
        return tuple(sorted([(str(x[0]), int(x[1])), (str(y[0]), int(y[1]))]))

    gt_keys = Counter(key(tuple(s.a), tuple(s.b)) for s in gt.stitches)
    mapped = Counter()
    unmapped = 0
    for s in pred.stitches:
        a, b = emap.get(tuple(s.a)), emap.get(tuple(s.b))
        if a is None or b is None:
            unmapped += 1
            continue
        mapped[key(a, b)] += 1
    tp = sum((mapped & gt_keys).values())
    n_pred, n_gt = len(pred.stitches), len(gt.stitches)
    prec = tp / n_pred if n_pred else (1.0 if n_gt == 0 else 0.0)
    rec = tp / n_gt if n_gt else (1.0 if n_pred == 0 else 0.0)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "n_pred": n_pred, "n_gt": n_gt,
            "unmapped_pred": unmapped}


def evaluate_pair(pred: Pattern, gt: Pattern, **kw) -> Dict[str, Any]:
    """panel_iou_cd + stitch_f1 in one call (flat dict without per-panel rows)."""
    m = panel_iou_cd(pred, gt, **kw)
    s = stitch_f1(pred, gt, matching=m)
    out = {k: v for k, v in m.items() if k not in ("per_panel", "matching")}
    out.update({f"stitch_{k}": v for k, v in s.items()})
    return out


# ----------------------------------------------------------------------------------------------------------
# 3D
# ----------------------------------------------------------------------------------------------------------
def _points3(x: Any) -> np.ndarray:
    for attr in ("vertices", "positions", "points"):
        if hasattr(x, attr):
            x = getattr(x, attr)
            break
    a = np.asarray(x, dtype=float)
    if a.ndim == 3:  # (frames, N, 3): use the last frame
        a = a[-1]
    return a.reshape(-1, 3)


def chamfer_3d(a: Any, b: Any, reduction: str = "mean", squared: bool = False) -> float:
    """Symmetric Chamfer distance between two 3D point sets (arrays (N,3) or objects with .vertices/.positions).

    reduction='mean': 0.5 (mean_a d + mean_b d); 'sum': mean_a d + mean_b d (the PatternGSL/ChatGarment-style sum
    convention). ``squared`` uses squared distances. Units follow the inputs (mm in this project)."""
    A, B = _points3(a), _points3(b)
    if len(A) == 0 or len(B) == 0:
        return float("inf")
    da, _ = cKDTree(B).query(A)
    db, _ = cKDTree(A).query(B)
    if squared:
        da, db = da ** 2, db ** 2
    s = float(np.mean(da)) + float(np.mean(db))
    return 0.5 * s if reduction == "mean" else s


# ----------------------------------------------------------------------------------------------------------
# coverage
# ----------------------------------------------------------------------------------------------------------
def coverage(designs: Iterable[Any], representable_fn: Callable[[Any], Any], alpha: float = 0.05) -> Dict[str, Any]:
    """Coverage axis of E1: fraction of (out-of-template) designs that a method can represent, and that are valid.

    ``representable_fn(design)`` returns a bool (representable, validity unknown) or a dict
    ``{"representable": bool, "valid": bool | None}``. An exception counts as not representable and is recorded.
    Returns counts, rates and Wilson intervals."""
    from .stats import wilson_ci
    n = n_rep = n_valid = n_valid_known = 0
    rows = []
    for d in designs:
        n += 1
        err = None
        try:
            r = representable_fn(d)
        except Exception as e:  # noqa: BLE001 - a crash is a coverage failure, recorded
            r, err = {"representable": False, "valid": False}, repr(e)
        if isinstance(r, dict):
            rep, val = bool(r.get("representable", False)), r.get("valid")
        else:
            rep, val = bool(r), None
        n_rep += rep
        if val is not None:
            n_valid_known += 1
            n_valid += bool(val) and rep
        rows.append({"design": getattr(d, "name", d) if not isinstance(d, dict) else d.get("id", ""),
                     "representable": rep, "valid": val, "error": err})
    out = {"n": n, "n_representable": n_rep, "n_valid": n_valid, "n_valid_known": n_valid_known,
           "coverage": n_rep / n if n else float("nan"),
           "coverage_valid": n_valid / n if n and n_valid_known else float("nan"), "rows": rows}
    if n:
        out["coverage_ci"] = wilson_ci(n_rep, n, alpha)
        if n_valid_known:
            out["coverage_valid_ci"] = wilson_ci(n_valid, n, alpha)
    return out
