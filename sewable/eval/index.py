"""Layered manufacturability index (direction-3 "index and re-evaluation" layer, R5).

This is a DIAGNOSTIC, not a score: it reports each layer separately, with hard fails (the pattern cannot go to a
cutting room as is) and soft measurements (how good it is when it can). There is deliberately no single scalar,
because the layers are not commensurable (a 2 % marker-utilisation gain does not compensate a 4 mm seam mismatch)
and because simulation success is unreliable as a validity signal (E4).

Layers
  format       T0 structure (hard), T3 export round trip / D6673 rules (hard when evaluated), compiled provenance
  sewability   T1 cut geometry (hard), T2 seams by declared intent (hard), T2g grain (soft), seam pass fraction
  solvability  solver converged and no unsolvable set (hard when evaluated)
  nesting      T4 marker utilisation (soft)
  simulation   T5 / pipeline outcome, seam-alignment error, penetrations (soft, never a hard fail)

Overall status: ``fail`` if any hard layer fails, ``incomplete`` if no hard fail but a hard layer was not
evaluated, otherwise ``pass``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import numpy as np

from .sewability import level_status, report_items

__all__ = ["manufacturability_index", "HARD_LAYERS"]

HARD_LAYERS = ("format", "sewability", "solvability")


def _get(obj: Any, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if isinstance(obj, Mapping) and k in obj:
            return obj[k]
        if not isinstance(obj, Mapping) and hasattr(obj, k):
            return getattr(obj, k)
    return default


def _status_hard(st: str) -> str:
    return {"fail": "fail", "warn": "pass", "pass": "pass", "skip": "not_evaluated", "not_evaluated": "not_evaluated"}[st]


def _provenance_counts(compiled: Any) -> Dict[str, int]:
    """Count provenance tags found on the compiled pieces (duck-typed: any attribute/key named 'provenance')."""
    counts: Dict[str, int] = {}
    pieces = _get(compiled, "pieces", default={}) or {}
    items = pieces.values() if isinstance(pieces, Mapping) else pieces
    for pc in items:
        prov = _get(pc, "provenance", default=None)
        vals: List[Any] = []
        if isinstance(prov, Mapping):
            vals = list(prov.values())
        elif isinstance(prov, str):
            vals = [prov]
        fields = pc.values() if isinstance(pc, Mapping) else (vars(pc).values() if hasattr(pc, "__dict__") else [])
        for f in fields:
            p = _get(f, "provenance", default=None)
            if isinstance(p, str):
                vals.append(p)
        for v in vals:
            counts[str(v)] = counts.get(str(v), 0) + 1
    return counts


def manufacturability_index(report: Any, compiled: Any = None, nest: Any = None, sim: Any = None,
                            solve: Any = None) -> Dict[str, Any]:
    """Layered manufacturability diagnostic for one pattern.

    report    SewCheck report (Report object, dict or item list, CONVENTIONS §5)
    compiled  CompiledPattern (optional; piece count and provenance census)
    nest      nesting diagnostic dict from ``compile.nesting.nest_strip`` (``utilisation``)
    sim       pipeline simulation result / D5 report dict (``success``/``static``, ``seam_alignment_mm``, penetrations)
    solve     SolveResult or dict (``converged``, ``unsolvable``, ``max_residual_mm``)
    Returns {"layers": {...}, "hard_fail": bool, "hard_fail_layers": [...], "status": ..., "note": ...}."""
    items = report_items(report)
    st = {lv: level_status(report, lv) for lv in ("T0", "T1", "T2", "T2g", "T3", "T4", "T5")}
    layers: Dict[str, Dict[str, Any]] = {}

    # ---- format ------------------------------------------------------------------------------------------
    t0, t3 = _status_hard(st["T0"]), _status_hard(st["T3"])
    fmt_status = "fail" if "fail" in (t0, t3) else ("not_evaluated" if "not_evaluated" in (t0, t3) else "pass")
    fmt: Dict[str, Any] = {"status": fmt_status, "T0": st["T0"], "T3": st["T3"], "hard": True}
    if compiled is not None:
        pieces = _get(compiled, "pieces", default={}) or {}
        fmt["n_pieces"] = len(pieces)
        prov = _provenance_counts(compiled)
        fmt["provenance_counts"] = prov
        if prov:
            fmt["provenance_unknown_frac"] = prov.get("unknown", 0) / sum(prov.values())
    layers["format"] = fmt

    # ---- sewability --------------------------------------------------------------------------------------
    t1, t2 = _status_hard(st["T1"]), _status_hard(st["T2"])
    sew_status = "fail" if "fail" in (t1, t2) else ("not_evaluated" if "not_evaluated" in (t1, t2) else "pass")
    t2_items = [i for i in items if i.get("level") == "T2" and i.get("status") in ("pass", "warn", "fail")]
    seam_vals = [float(i["value"]) for i in t2_items if i.get("check") == "seam_length" and i.get("value") is not None
                 and i.get("unit") == "mm"]
    layers["sewability"] = {
        "status": sew_status, "T1": st["T1"], "T2": st["T2"], "T2g": st["T2g"], "hard": True,
        "spr": sew_status == "pass",
        "t2_items": len(t2_items),
        "t2_pass_frac": (sum(i["status"] != "fail" for i in t2_items) / len(t2_items)) if t2_items else None,
        "n_warn": sum(1 for i in items if i.get("level") in ("T1", "T2") and i.get("status") == "warn"),
        "worst_seam_mm": max(seam_vals) if seam_vals else None,
        "failed_checks": sorted({f"{i.get('level')}:{i.get('check')}" for i in items
                                 if i.get("level") in ("T1", "T2") and i.get("status") == "fail"}),
        "grain_soft": st["T2g"],
    }

    # ---- solvability -------------------------------------------------------------------------------------
    if solve is not None:
        conv = bool(_get(solve, "converged", default=False))
        uns = list(_get(solve, "unsolvable", default=[]) or [])
        sol = {"status": "pass" if conv and not uns else "fail", "converged": conv, "unsolvable": uns,
               "max_residual_mm": _get(solve, "max_residual_mm"), "hard": True}
    else:
        sitems = [i for i in items if "solv" in str(i.get("check", ""))]
        if sitems:
            bad = any(i.get("status") == "fail" for i in sitems)
            sol = {"status": "fail" if bad else "pass", "from_report": True, "hard": True}
        else:
            sol = {"status": "not_evaluated", "hard": True}
    layers["solvability"] = sol

    # ---- nesting (soft) ----------------------------------------------------------------------------------
    if nest is not None:
        u = _get(nest, "utilisation", "utilization", "util")
        layers["nesting"] = {"status": "measured", "utilisation": u, "fabric_width_mm": _get(nest, "fabric_width_mm"),
                             "length_mm": _get(nest, "length_mm", "marker_length_mm"), "T4": st["T4"], "hard": False}
    else:
        layers["nesting"] = {"status": "measured" if st["T4"] != "not_evaluated" else "not_evaluated", "T4": st["T4"], "hard": False}

    # ---- simulation (soft, never hard) ---------------------------------------------------------------------
    if sim is not None:
        sa = _get(sim, "seam_alignment_mm")
        vals = list(sa.values()) if isinstance(sa, Mapping) else (list(np.ravel(sa)) if sa is not None else [])
        vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
        layers["simulation"] = {
            "status": "measured", "success": _get(sim, "success", "static", "converged"),
            "seam_alignment_max_mm": max(vals) if vals else None,
            "seam_alignment_mean_mm": float(np.mean(vals)) if vals else None,
            "body_penetrations": _get(sim, "body_penetrations", "penetrations"),
            "self_collisions": _get(sim, "self_collisions"), "T5": st["T5"], "hard": False,
            "note": "simulation outcome is reported, not used as a validity criterion (see E4)"}
    else:
        layers["simulation"] = {"status": "measured" if st["T5"] != "not_evaluated" else "not_evaluated", "T5": st["T5"], "hard": False}

    hard_fail_layers = [k for k in HARD_LAYERS if layers[k]["status"] == "fail"]
    not_eval = [k for k in HARD_LAYERS if layers[k]["status"] == "not_evaluated"]
    status = "fail" if hard_fail_layers else ("incomplete" if not_eval else "pass")
    return {"layers": layers, "hard_fail": bool(hard_fail_layers), "hard_fail_layers": hard_fail_layers,
            "not_evaluated": not_eval, "status": status,
            "note": "layered diagnostic; no scalar aggregate by design (docs/eval.md §Index)"}
