"""T2 seams, judged by DECLARED intent.

Intent source, in order: the seam relation of the ConstraintGraph covering the stitch (seam_equal | ease | gather);
without a graph, `stitch.type` (plain | ease | gather); otherwise the seam is scored as plain and flagged
`intent_missing`. Intent is never inferred from the measured length ratio (CONVENTIONS.md §3, §8.3).

Checks: seam_length (seam_equal), ease_ratio (ease), gather_ratio (gather), ease_orientation, dart_leg_length,
dart_apex, mirror_residual, corner_discontinuity, orphan_panel, seam_unstitched, stitched_hem, intent_missing.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.constraints import ConstraintGraph, EASE_STRICT
from .seamline import seam_line_residual
from ..core.pattern import Pattern, Stitch
from .config import CheckConfig
from .report import Report

L = "T2"


# ------------------------------------------------------------------------------------------------
def resolve_intent(p: Pattern, graph: Optional[ConstraintGraph]) -> List[Dict[str, Any]]:
    """Per stitch: {'stitch', 'type' (seam_equal|ease|gather), 'a', 'b', 'params', 'constraint', 'source',
    'intent_missing'}. `a`/`b` follow the declaration (long/gathered side first for ease/gather)."""
    out = []
    for k, s in enumerate(p.stitches):
        rec = {"stitch": k, "a": tuple(s.a), "b": tuple(s.b), "params": {}, "constraint": None,
               "intent_missing": False}
        c = graph.seam_relation_for_stitch(s.a, s.b) if graph is not None else None
        if c is not None:
            rec.update(type=c.type, a=tuple(c.args["a"]), b=tuple(c.args["b"]), constraint=c.id, source=f"graph:{c.provenance}")
            if c.type == "ease":
                rec["params"] = {"r_max": float(c.args["r_max"])}
            elif c.type == "gather":
                rec["params"] = {"r": float(c.args["r"])}
        elif graph is None and s.type in ("plain", "ease", "gather"):
            rec["source"] = f"stitch:{s.intent_source}"
            if s.type == "plain":
                rec["type"] = "seam_equal"
            elif s.type == "ease":
                rec["type"] = "ease"
                rec["params"] = {"r_max": float(s.meta.get("r_max", EASE_STRICT))}
            else:
                rec["type"] = "gather"
                rec["params"] = {"r": float(s.meta["ratio"])} if "ratio" in s.meta else {}
        else:
            rec.update(type="seam_equal", source="none", intent_missing=True)
        out.append(rec)
    return out


def _ids(rec, La, Lb) -> Dict[str, Any]:
    return {"stitch": rec["stitch"], "panels": [rec["a"][0], rec["b"][0]], "edges": [rec["a"][1], rec["b"][1]],
            "constraint": rec["constraint"], "type": rec["type"], "source": rec["source"],
            "La": round(La, 3), "Lb": round(Lb, 3)}


def _grade(x: float, pass_t: float, warn_t: float) -> str:
    return "pass" if x <= pass_t else ("warn" if x <= warn_t else "fail")


def _seam_equal(rep, rec, La, Lb, cfg):
    dL = abs(La - Lb)
    st = _grade(dL, cfg.plain_pass_mm, cfg.plain_warn_mm)
    msg = {"pass": "", "warn": "seam lengths differ beyond 1 mm", "fail": "seam lengths differ beyond practitioner tolerance"}[st]
    if rec["intent_missing"] and st != "pass":
        msg += " (intent missing, scored as plain)"
    rep.add(L, "seam_length", st, _ids(rec, La, Lb), dL, cfg.plain_pass_mm if st == "pass" else cfg.plain_warn_mm, "mm", msg)


def _ease(rep, rec, La, Lb, cfg):
    ids = _ids(rec, La, Lb)
    if La < Lb - cfg.plain_pass_mm:
        rep.add(L, "ease_orientation", "warn", ids, La - Lb, 0.0, "mm",
                "declared eased (long) side `a` is the shorter edge; magnitude evaluated with sides swapped")
        La, Lb = Lb, La
    r_max = rec["params"].get("r_max", EASE_STRICT)
    bound = {"declared": r_max, "strict": cfg.ease_strict_ratio, "loose": cfg.ease_loose_ratio}[cfg.ease_policy]
    if r_max > cfg.ease_loose_ratio:
        rep.add(L, "ease_declaration", "warn", ids, r_max, cfg.ease_loose_ratio, "",
                "declared ease bound exceeds the textbook range")
    ratio = La / max(Lb, 1e-9) - 1.0
    excess = La / (1.0 + bound) - Lb          # D-025: on the seam line (after easing)
    deficit = Lb - La
    worst = max(excess, deficit, 0.0)
    if worst <= cfg.plain_pass_mm:
        st, msg = "pass", ""
    elif ratio <= cfg.ease_loose_ratio and deficit <= cfg.plain_warn_mm:
        st, msg = "warn", "ease outside the declared bound but within the textbook range"
    else:
        st, msg = "fail", "measured ease cannot be eased in (outside declared bound and textbook range)"
    rep.add(L, "ease_ratio", st, ids, ratio, bound, "ratio", msg)


def _gather(rep, rec, La, Lb, cfg):
    ids = _ids(rec, La, Lb)
    if La < Lb:
        rep.add(L, "ease_orientation", "warn", ids, La - Lb, 0.0, "mm",
                "declared gathered side `a` is the shorter edge; evaluated with sides swapped")
        La, Lb = Lb, La
    ratio = La / max(Lb, 1e-9)
    r = rec["params"].get("r")
    if r is None:
        st = "pass" if ratio - 1.0 >= cfg.gather_min_ratio else "fail"
        rep.add(L, "gather_ratio", "warn" if st == "pass" else "fail", ids, ratio, 1.0 + cfg.gather_min_ratio, "ratio",
                "gather ratio not declared; only the minimum gather was checked" if st == "pass"
                else "declared gather but edges are not gathered")
        return
    diff = abs(ratio - r)
    if cfg.gather_policy == "ratio":
        st = _grade(diff, cfg.gather_ratio_tol, cfg.gather_ratio_warn)
        rep.add(L, "gather_ratio", st, {**ids, "r_declared": r}, ratio, r, "ratio",
                "" if st == "pass" else f"measured gather ratio differs from declared r={r:.3f}")
        return
    # D-024 / D-025: the declared gather's residual on the seam line (after gathering) in mm, graded like a plain
    # seam; the ratio difference is informational
    resid = seam_line_residual("gather", La, Lb, r)
    st = _grade(resid, cfg.plain_pass_mm, cfg.plain_warn_mm)
    rep.add(L, "gather_ratio", st, {**ids, "r_declared": r, "ratio": ratio, "ratio_diff": diff}, resid,
            cfg.plain_pass_mm if st == "pass" else cfg.plain_warn_mm, "mm",
            "" if st == "pass" else f"seam line after gathering by r={r:.3f} differs by {resid:.1f} mm")


# ------------------------------------------------------------------------------------------------
def _partner_vertex(p: Pattern, s: Stitch, side, at_end: bool) -> Tuple[str, int]:
    other = s.b if tuple(side) == tuple(s.a) else s.a
    pan = p.panels[other[0]]
    i, j = pan.endpoints[other[1]]
    if not s.flip:
        return other[0], (j if at_end else i)
    return other[0], (i if at_end else j)


def _darts(p: Pattern, rep: Report, cfg: CheckConfig, graph: ConstraintGraph) -> None:
    for c in graph.by_type("dart"):
        l1, l2 = tuple(c.args["leg1"]), tuple(c.args["leg2"])
        apn, avi = c.args["apex"]
        try:
            e1, e2 = p.edge(l1), p.edge(l2)
        except (KeyError, IndexError):
            continue
        L1, L2 = e1.length(), e2.length()
        ids = {"constraint": c.id, "panels": [l1[0], l2[0]], "edges": [l1[1], l2[1]], "L1": round(L1, 3), "L2": round(L2, 3)}
        d = abs(L1 - L2)
        st = _grade(d, cfg.dart_leg_pass_mm, cfg.dart_leg_warn_mm)
        rep.add(L, "dart_leg_length", st, ids, d, cfg.dart_leg_pass_mm if st == "pass" else cfg.dart_leg_warn_mm, "mm",
                "" if st == "pass" else "dart legs differ in length")
        ok = True
        for (pn, ei) in (l1, l2):
            if pn != apn or int(avi) not in p.panels[pn].endpoints[ei]:
                ok = False
        rep.add(L, "dart_apex", "pass" if ok else "fail", {**ids, "apex": [apn, int(avi)]}, message="" if ok else
                "dart legs do not share the declared apex vertex")


def _mirrors(p: Pattern, rep: Report, cfg: CheckConfig, graph: ConstraintGraph) -> None:
    from ..compile.geom import mirror_residual
    for c in graph.by_type("mirror"):
        pa, pb = c.args["panel_a"], c.args["panel_b"]
        if pa not in p.panels or pb not in p.panels:
            continue
        r = mirror_residual(p.panels[pa], p.panels[pb], c.args["axis"])
        st = _grade(r["max_mm"], cfg.mirror_pass_mm, cfg.mirror_warn_mm)
        rep.add(L, "mirror_residual", st, {"constraint": c.id, "panels": [pa, pb]}, r["max_mm"],
                cfg.mirror_pass_mm if st == "pass" else cfg.mirror_warn_mm, "mm",
                "" if st == "pass" else "panel_b is not the mirror image of panel_a")


def check_t2(p: Pattern, rep: Report, cfg: CheckConfig, graph: Optional[ConstraintGraph] = None) -> None:
    recs = resolve_intent(p, graph)
    n_missing = 0
    for rec in recs:
        try:
            La, Lb = p.edge(rec["a"]).length(), p.edge(rec["b"]).length()
        except (KeyError, IndexError):
            continue
        n_missing += int(rec["intent_missing"])
        {"seam_equal": _seam_equal, "ease": _ease, "gather": _gather}[rec["type"]](rep, rec, La, Lb, cfg)
    if graph is None:
        n_stitch = sum(1 for r in recs if r["source"].startswith("stitch"))
        rep.add(L, "intent_missing", "warn", {"n_from_stitch_type": n_stitch, "n_unknown": n_missing}, n_missing, 0, "",
                "no constraint graph: intent taken from stitch.type; stitches of unknown type scored as plain")
    elif n_missing:
        rep.add(L, "intent_missing", "warn", {"n_unknown": n_missing}, n_missing, 0, "",
                "stitches without a declared seam relation were scored as plain")
    if graph is not None:
        _darts(p, rep, cfg, graph)
        _mirrors(p, rep, cfg, graph)
    stitched = p.stitched_edges()
    # orphan panels / role consistency
    if len(p.panels) > 1:
        for name, pan in p.panels.items():
            if not any((name, i) in stitched for i in range(pan.n_edges())):
                rep.add(L, "orphan_panel", "warn", {"panel": name}, message="panel has no stitched edge")
    for name, pan in p.panels.items():
        for i, role in enumerate(pan.roles):
            st = (name, i) in stitched
            if role == "seam" and not st:
                rep.add(L, "seam_unstitched", "warn", {"panel": name, "edge": i}, message="edge declared seam but not stitched")
            if role in ("hem", "fold") and st:
                rep.add(L, "stitched_hem", "warn", {"panel": name, "edge": i}, message=f"edge declared {role} but stitched")
    # corner continuity: consecutive stitched edges whose partners lie on one panel must meet at one partner vertex
    for name, pan in p.panels.items():
        n = pan.n_edges()
        for k in range(n):
            e_in, e_out = (name, (k - 1) % n), (name, k)
            if e_in not in stitched or e_out not in stitched:
                continue
            s_in, s_out = p.stitches[stitched[e_in][0]], p.stitches[stitched[e_out][0]]
            pn_in, v_in = _partner_vertex(p, s_in, e_in, at_end=True)
            pn_out, v_out = _partner_vertex(p, s_out, e_out, at_end=False)
            if pn_in != pn_out or (pn_in == name and s_in is s_out):
                continue  # three-way corner or self-stitch: not judged in 2D
            q = p.panels[pn_in]
            d = float(np.linalg.norm(q.vertices[v_in] - q.vertices[v_out]))
            ids = {"panel": name, "vertex": int(pan.endpoints[k][0]), "partner": pn_in,
                   "stitches": [stitched[e_in][0], stitched[e_out][0]]}
            if d > cfg.corner_tol_mm:
                rep.add(L, "corner_discontinuity", "warn", ids, d, cfg.corner_tol_mm, "mm",
                        "adjacent seams do not meet at a common partner vertex (check flip)")
            else:
                rep.add(L, "corner_continuity", "pass", ids, d, cfg.corner_tol_mm, "mm")


def seam_table(p: Pattern, graph: Optional[ConstraintGraph] = None) -> List[Dict[str, Any]]:
    """Per-stitch table (lengths, mismatch, declared intent) for census scripts."""
    rows = []
    for rec in resolve_intent(p, graph):
        try:
            La, Lb = p.edge(rec["a"]).length(), p.edge(rec["b"]).length()
        except (KeyError, IndexError):
            continue
        rows.append({"pattern": p.name, "stitch": rec["stitch"], "a": f"{rec['a'][0]}:{rec['a'][1]}",
                     "b": f"{rec['b'][0]}:{rec['b'][1]}", "La_mm": La, "Lb_mm": Lb, "dL_mm": abs(La - Lb),
                     "ratio": max(La, Lb) / max(min(La, Lb), 1e-9) - 1.0, "type": rec["type"], "source": rec["source"],
                     "intent_missing": rec["intent_missing"], "same_panel": rec["a"][0] == rec["b"][0]})
    return rows
