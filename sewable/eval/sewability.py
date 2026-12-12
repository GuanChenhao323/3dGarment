"""Sewability aggregation (SPR over SewCheck reports) and the seam census (E0 tool).

SewCheck itself lives in ``sewable.check`` (agent C). This module only aggregates its reports and measures seam
lengths, so it works with either a ``sewable.check.Report`` object or a plain report dict / item list in the
format of CONVENTIONS.md §5. ``sewable.check`` is imported late and is optional.

Seam census: for every stitch, the two sew-line arc lengths, |ΔL|, the declared intent (from the constraint graph,
else from ``stitch.type``; never inferred from the measured ratio, CONVENTIONS §3) and the status under the
CONVENTIONS §4 thresholds. Plain seams (seam_equal, or plain/unknown stitches) are summarised as the distribution
of |ΔL| and the fractions beyond 1 mm and 3 mm. This is the instrument of the E0 go criterion "free-form
generators show ≥ 10 % of plain seams beyond 3 mm while ground truth shows < 2 %".

Intent transfer (D-003): free-form baselines declare no intent, so ``baseline_graph`` labels every seam
``seam_equal`` and an eased sleeve cap would count as a plain failure. :func:`intent_transfer` maps each predicted
stitch onto a GT stitch with the E1 matching (Hungarian panels + edges on centroid-aligned Chamfer,
``metrics.match_panels`` / ``metrics.match_edges``, as in stitch F1) and copies the GT's DECLARED relation
(provenance ``derived``, ``meta.source = 'gt_match'``). The measured ratio never chooses the relation or its
orientation. Every row carries ``intent_source`` in ``declared | gt_match | unmatched``;
:func:`transfer_census_summary` gives the three D-003 numbers.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sewable.core import Constraint, ConstraintGraph, Pattern, EASE_STRICT, GATHER_MIN, seam_relations_from_stitches
from sewable.check.seamline import seam_line_residual
from sewable.gen.schema import GATHER_BELOW_FLOOR, schema_violations

__all__ = ["PLAIN_PASS_MM", "PLAIN_FAIL_MM", "seam_rows", "seam_census", "census_summary", "t2_proxy",
           "intent_transfer", "transfer_census_summary",
           "relation_residual", "seam_relation_residuals", "report_items", "level_status", "spr_from_report", "t2_from_report",
           "aggregate_spr", "run_sewcheck", "schema_rejection", "rejection_census"]

PLAIN_PASS_MM = 1.0   # CONVENTIONS §4: plain |ΔL| <= 1 mm pass
PLAIN_FAIL_MM = 3.0   # <= 3 mm warn, > 3 mm fail
EASE_LOOSE = 0.08
UNDECLARED_PROVENANCE = ("derived", "configured", "unknown")   # filled at export time, not a declaration (§8.2)
HIST_EDGES_MM = [0.0, 0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, float("inf")]
LEVELS = ("T0", "T1", "T2", "T2g", "T3", "T4", "T5")


# ----------------------------------------------------------------------------------------------------------
# seam census
# ----------------------------------------------------------------------------------------------------------
def _relation_for(graph: Optional[ConstraintGraph], a, b):
    if graph is None:
        return None
    try:
        return graph.seam_relation_for_stitch(a, b)
    except Exception:
        return None


def _intent_source(c: Optional[Constraint], stitch: Any) -> str:
    """'declared' | 'gt_match' | 'unmatched' for one stitch and its seam relation (or None).

    A relation copied by :func:`intent_transfer` is ``gt_match``. A relation flagged ``intent_missing`` or
    ``source='unmatched'``, and a derived / configured / unknown relation over an undeclared stitch (``baseline_graph``
    labels such seams seam_equal by default), are ``unmatched``. Without a relation a declared ``stitch.type`` counts."""
    declared_type = getattr(stitch, "type", "unknown") in ("plain", "ease", "gather")
    if c is None:
        return "declared" if declared_type else "unmatched"
    if c.meta.get("source") == "gt_match":
        return "gt_match"
    if c.meta.get("intent_missing") or c.meta.get("source") == "unmatched":
        return "unmatched"
    if c.provenance in UNDECLARED_PROVENANCE and not declared_type:
        return "unmatched"
    return "declared"


def seam_rows(pattern: Pattern, graph: Optional[ConstraintGraph] = None, source: str = "",
              ease_r_max: float = EASE_STRICT) -> List[Dict[str, Any]]:
    """One row per stitch: lengths, |ΔL|, declared intent and its source, CONVENTIONS §4 status.

    ``intent_source`` is ``declared | gt_match | unmatched`` (D-003, :func:`_intent_source`); ``intent_from`` keeps
    the detailed origin (``graph:<provenance>``, ``stitch:<intent_source>``, ``missing``, ``invalid_ref``)."""
    rows = []
    for k, s in enumerate(pattern.stitches):
        row: Dict[str, Any] = {"source": source, "pattern": pattern.name, "stitch": k,
                               "a": f"{s.a[0]}:{s.a[1]}", "b": f"{s.b[0]}:{s.b[1]}", "same_panel": s.a[0] == s.b[0]}
        c = _relation_for(graph, s.a, s.b)
        isrc = _intent_source(c, s)
        try:
            La, Lb = float(pattern.edge(s.a).length()), float(pattern.edge(s.b).length())
        except (KeyError, IndexError) as e:
            row.update({"La_mm": np.nan, "Lb_mm": np.nan, "dL_mm": np.nan, "ratio": np.nan, "intent": "invalid",
                        "intent_source": isrc, "intent_from": "invalid_ref", "status": "fail",
                        "intent_missing": isrc == "unmatched", "error": repr(e)})
            rows.append(row)
            continue
        if c is not None:
            intent = {"seam_equal": "plain", "ease": "ease", "gather": "gather"}[c.type]
            src = f"graph:{c.provenance}"
            r_decl = float(c.args.get("r", np.nan)) if c.type == "gather" else (float(c.args.get("r_max", ease_r_max)) if c.type == "ease" else np.nan)
        elif s.type in ("plain", "ease", "gather"):
            intent, src = s.type, f"stitch:{s.intent_source}"
            r_decl = float(s.meta.get("ratio", np.nan)) if s.type == "gather" else (float(s.meta.get("r_max", ease_r_max)) if s.type == "ease" else np.nan)
        else:
            intent, src, r_decl = "plain", "missing", np.nan   # CONVENTIONS §3: evaluated as plain, flagged
        dL = abs(La - Lb)
        lo, hi = min(La, Lb), max(La, Lb)
        ratio = hi / lo - 1.0 if lo > 1e-9 else np.inf
        # D-024 / D-025: one rule for plain, ease and gather - the declared relation's residual on the SEAM LINE in
        # mm (the taxonomy's `relation_residual`, declared orientation), pass <= PLAIN_PASS_MM, warn <=
        # PLAIN_FAIL_MM, fail above. The ratio is informational only (EASE_LOOSE / GATHER_MIN grade nothing).
        if c is not None:
            resid = relation_residual(pattern, c)
        elif intent == "plain":
            resid = dL
        elif intent == "ease":
            rmax = r_decl if np.isfinite(r_decl) else ease_r_max
            resid = seam_line_residual("ease", hi, lo, rmax)
        else:  # gather declared on the stitch only: the long side is the gathered one
            resid = seam_line_residual("gather", hi, lo, r_decl) if np.isfinite(r_decl) else np.nan
        if resid is None or not np.isfinite(resid):
            # gather without a declared ratio: only the schema minimum can be checked (never a pass)
            status = "warn" if intent == "gather" and ratio >= GATHER_MIN - 1e-9 else "fail"
        else:
            status = "pass" if resid <= PLAIN_PASS_MM else ("warn" if resid <= PLAIN_FAIL_MM else "fail")
        row.update({"La_mm": La, "Lb_mm": Lb, "dL_mm": dL, "ratio": ratio, "intent": intent, "intent_source": isrc,
                    "intent_from": src, "declared_r": r_decl, "residual_mm": resid, "status": status,
                    "intent_missing": isrc == "unmatched"})
        rows.append(row)
    return rows


def census_summary(rows: Sequence[Mapping[str, Any]], thresholds: Sequence[float] = (PLAIN_PASS_MM, PLAIN_FAIL_MM)) -> Dict[str, Any]:
    """Distribution of plain-seam |ΔL| and per-pattern aggregates of a list of :func:`seam_rows` rows."""
    plain = np.array([r["dL_mm"] for r in rows if r.get("intent") == "plain" and np.isfinite(r.get("dL_mm", np.nan))], dtype=float)
    pats = {}
    for r in rows:
        key = (r.get("source", ""), r.get("pattern", ""))
        pats.setdefault(key, []).append(r)
    out: Dict[str, Any] = {
        "n_patterns": len(pats), "n_seams": len(rows), "n_plain": int(plain.size),
        "n_ease": sum(1 for r in rows if r.get("intent") == "ease"),
        "n_gather": sum(1 for r in rows if r.get("intent") == "gather"),
        "n_invalid": sum(1 for r in rows if r.get("intent") == "invalid"),
        "frac_intent_missing": float(np.mean([bool(r.get("intent_missing")) for r in rows])) if rows else float("nan"),
    }
    for t in thresholds:
        out[f"frac_plain_gt_{t:g}mm"] = float(np.mean(plain > t)) if plain.size else float("nan")
    if plain.size:
        q = np.quantile(plain, [0.5, 0.9, 0.95, 0.99])
        out.update({"dL_mean_mm": float(plain.mean()), "dL_median_mm": float(q[0]), "dL_p90_mm": float(q[1]),
                    "dL_p95_mm": float(q[2]), "dL_p99_mm": float(q[3]), "dL_max_mm": float(plain.max())})
        h, _ = np.histogram(plain, bins=HIST_EDGES_MM)
        out["hist_edges_mm"] = [e if np.isfinite(e) else "inf" for e in HIST_EDGES_MM]
        out["hist_counts"] = h.tolist()
    worst = [max([r["dL_mm"] for r in rs if r.get("intent") == "plain" and np.isfinite(r.get("dL_mm", np.nan))] or [0.0])
             for rs in pats.values()]
    out["frac_patterns_any_plain_gt_3mm"] = float(np.mean(np.array(worst) > PLAIN_FAIL_MM)) if worst else float("nan")
    out["frac_patterns_seam_fail"] = float(np.mean([any(r.get("status") == "fail" for r in rs) for rs in pats.values()])) if pats else float("nan")
    out.update(transfer_census_summary(rows))
    return out


def transfer_census_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """The three D-003 numbers for one arm's :func:`seam_rows` (graph from :func:`intent_transfer`).

    * ``frac_unverifiable``: share of seams with no declared intent and no matched GT seam (``unmatched``).
    * ``frac_fail_transferred`` (main number; gate ``freeform_plain_gt3_min``): among ``gt_match`` seams, the share
      whose CONVENTIONS §4 status under the borrowed relation is ``fail``. NaN when no seam was matched.
    * ``frac_unexplainable``: share of seams with 1.08 < long/short < 1.10 (beyond loose ease, short of a gather),
      a lower bound no declared intent can explain. Reported only; it never sets intent (CONVENTIONS §3).
    * ``frac_fail_declared`` (D-007 GT comparison number): among ``declared`` seams, the share whose status under
      the declared relation is ``fail``: relation residual > 3 mm for plain, ease and gather alike (D-024). NaN
      without any.
    """
    n = len(rows)
    src = [r.get("intent_source") for r in rows]
    tr = [r for r in rows if r.get("intent_source") == "gt_match"]
    dc = [r for r in rows if r.get("intent_source") == "declared"]
    ratio = np.array([r.get("ratio", np.nan) for r in rows], dtype=float)
    fin = ratio[np.isfinite(ratio)]
    return {
        "n_declared": src.count("declared"), "n_gt_match": len(tr), "n_unmatched": src.count("unmatched"),
        "frac_unverifiable": src.count("unmatched") / n if n else float("nan"),
        "frac_fail_transferred": float(np.mean([r.get("status") == "fail" for r in tr])) if tr else float("nan"),
        "frac_warn_transferred": float(np.mean([r.get("status") == "warn" for r in tr])) if tr else float("nan"),
        "frac_fail_declared": float(np.mean([r.get("status") == "fail" for r in dc])) if dc else float("nan"),
        "frac_unexplainable": float(np.mean((fin > EASE_LOOSE) & (fin < GATHER_MIN))) if fin.size else float("nan"),
    }


def intent_transfer(pred_pattern: Pattern, gt_pattern: Pattern, gt_graph: Optional[ConstraintGraph] = None,
                    pred_graph: Optional[ConstraintGraph] = None, matching: Optional[Mapping[str, Any]] = None,
                    align: str = "centroid", panel_max_cost_mm: Optional[float] = None,
                    edge_max_cost_mm: Optional[float] = None) -> Tuple[ConstraintGraph, Dict[str, Any]]:
    """Seam relations for ``pred_pattern`` borrowed from the matched GT seams (D-003).

    Panels and edges are matched exactly as for stitch F1 (``metrics.match_panels`` + ``metrics.match_edges``;
    ``matching`` may be a precomputed ``panel_iou_cd`` result or its ``["matching"]``). A predicted stitch whose two
    edges map onto the two edges of a GT stitch with a declared relation gets a copy of that relation (type and
    args, provenance ``derived``, ``meta.source='gt_match'``); for ease / gather the GT's long / gathered side ``a``
    is carried to the predicted edge it maps from, never chosen by measured length. A relation the method itself
    declared in ``pred_graph`` is kept (``declared``). Every other stitch gets ``seam_equal`` with
    ``meta.intent_missing=True``, ``meta.source='unmatched'``. ``gt_graph`` defaults to the GT's stitch-derived graph.

    Returns (graph, info) with info = {n_stitches, n_declared, n_gt_match, n_unmatched, per_stitch, matching}."""
    from .metrics import match_edges, match_panels

    if gt_graph is None:
        gt_graph = seam_relations_from_stitches(gt_pattern, provenance="derived")
    if matching is None:
        matching = match_panels(pred_pattern, gt_pattern, align=align, max_cost_mm=panel_max_cost_mm)
    elif "matching" in matching:
        matching = matching["matching"]
    emap: Dict[Tuple[str, int], Tuple[str, int]] = {}
    for pn, gn, _ in matching["pairs"]:
        for ei, gj in match_edges(pred_pattern.panels[pn], gt_pattern.panels[gn], align, edge_max_cost_mm).items():
            emap[(pn, ei)] = (gn, gj)
    gt_stitch = {frozenset([tuple(s.a), tuple(s.b)]): s for s in gt_pattern.stitches}

    g = ConstraintGraph(meta={"source": "intent_transfer", "decision": "D-003", "gt": gt_pattern.name,
                              "pred": pred_pattern.name})
    per: List[Dict[str, Any]] = []
    for k, s in enumerate(pred_pattern.stitches):
        a, b = tuple(s.a), tuple(s.b)
        rec: Dict[str, Any] = {"stitch": k, "gt": None, "gt_constraint": None}
        own = _relation_for(pred_graph, a, b)
        if own is not None and _intent_source(own, s) == "declared":
            c = Constraint(own.type, dict(own.args), own.provenance, own.weight, own.soft, own.id,
                           {**own.meta, "source": "declared", "stitch": k})
            rec.update(source="declared", type=c.type)
            g.add(c)
            per.append(rec)
            continue
        ga, gb = emap.get(a), emap.get(b)
        # A construction relation alone does not make two edges a reference stitch.
        gc = _relation_for(gt_graph, ga, gb) if frozenset((ga, gb)) in gt_stitch else None
        if gc is not None and _intent_source(gc, gt_stitch.get(frozenset([ga, gb]))) != "declared":
            gc = None   # the GT itself declares no intent here: nothing to borrow
        if gc is not None:
            args = dict(gc.args)
            # side correspondence through the edge map: the pred edge mapped onto the GT's `a` becomes `a`
            args["a"], args["b"] = (a, b) if tuple(gc.args["a"]) == ga else (b, a)
            c = Constraint(gc.type, args, "derived", meta={"source": "gt_match", "gt_id": gc.id,
                                                            "gt_edges": [list(ga), list(gb)], "stitch": k})
            rec.update(source="gt_match", type=c.type, gt=[list(ga), list(gb)], gt_constraint=gc.id)
        else:
            c = Constraint("seam_equal", {"a": a, "b": b}, "derived",
                           meta={"source": "unmatched", "intent_missing": True, "stitch": k})
            rec.update(source="unmatched", type="seam_equal",
                       reason="edge_unmatched" if ga is None or gb is None else "no_declared_gt_seam")
        c.id = f"d:{k}"
        g.add(c)
        per.append(rec)
    srcs = [r["source"] for r in per]
    info = {"n_stitches": len(per), "n_declared": srcs.count("declared"), "n_gt_match": srcs.count("gt_match"),
            "n_unmatched": srcs.count("unmatched"), "per_stitch": per, "matching": matching}
    return g, info


def seam_census(patterns: Iterable[Any], graphs: Optional[Iterable[Optional[ConstraintGraph]]] = None,
                source: str = "", thresholds: Sequence[float] = (PLAIN_PASS_MM, PLAIN_FAIL_MM)) -> Dict[str, Any]:
    """Seam census over a set of patterns. ``patterns`` items may be ``Pattern`` or ``(Pattern, graph)``."""
    rows: List[Dict[str, Any]] = []
    glist = list(graphs) if graphs is not None else None
    for i, item in enumerate(patterns):
        if isinstance(item, tuple):
            p, g = item
        else:
            p, g = item, (glist[i] if glist is not None else None)
        rows.extend(seam_rows(p, g, source))
    return {"rows": rows, "summary": census_summary(rows, thresholds)}


def schema_rejection(pattern: Pattern, graph: Optional[ConstraintGraph]) -> List[str]:
    """D-026: schema violations that reject a CONSTRAINED prediction before any sewability grading (iron rule 2).

    A stitch without a declared seam relation, or an edge in two seam relations (recorded by the decoder in
    ``graph.meta['schema_violations']``, since it skips the second relation). Empty list = gradable. Free-form arms
    declare nothing and get intent by transfer, so this is never applied to them."""
    g = graph if graph is not None else ConstraintGraph()
    found = [str(q) for q in (g.meta or {}).get("schema_violations") or []]
    try:
        found += schema_violations(g.validate_against(pattern))
    except Exception as e:  # noqa: BLE001 - a broken reference is itself a schema failure
        found.append(f"graph validation error {type(e).__name__}: {e}")
    return list(dict.fromkeys(found))


def _violation_kind(q: str) -> str:
    if GATHER_BELOW_FLOOR in q:
        return "gather_below_floor"
    return "stitch_without_relation" if "has no seam relation" in q else (
        "edge_in_two_relations" if "seam relation" in q else "invalid_graph")


def _violation_kinds(v: Sequence[str]) -> set:
    """Rejection reasons of one pattern; a bare stitch explained by a sub-floor gather (D-027) counts only as that."""
    kinds = {_violation_kind(q) for q in v}
    stitch = lambda q: q.split(" has no seam relation")[0]
    below = {stitch(q) for q in v if GATHER_BELOW_FLOOR in q}
    if below and all(stitch(q) in below for q in v if _violation_kind(q) == "stitch_without_relation"):
        kinds.discard("stitch_without_relation")
    return kinds


def rejection_census(items: Iterable[Mapping[str, Any]], source: str = "") -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """D-026 sewability count over constrained predictions (``iter_patterns`` items: pattern, graph).

    Every item stays in the denominator: an unparsed item or a schema rejection is counted as rejected and never
    graded; the rest are graded by :func:`seam_rows` with their declared relations. ``rejection_rate``,
    ``graded_pass_rate`` (no seam fails) and ``graded_fail_rate`` share the denominator ``n_patterns`` and sum to 1.
    Returns (summary, seam rows of the graded patterns)."""
    n = n_rej = n_pass = 0
    reasons: Dict[str, int] = {}
    rows: List[Dict[str, Any]] = []
    for it in items:
        n += 1
        p, g = it.get("pattern"), it.get("graph")
        v = ["parse failure"] if p is None else schema_rejection(p, g)
        if v:
            n_rej += 1
            for kind in sorted({"parse_failure"} if p is None else _violation_kinds(v)):
                reasons[kind] = reasons.get(kind, 0) + 1
            continue
        r = _rows_with_id(seam_rows(p, g, source), str(it.get("id", p.name)))
        rows += r
        n_pass += int(all(x["status"] != "fail" for x in r))
    d = max(n, 1)
    n_graded = n - n_rej
    return ({"n_patterns": n, "n_rejected": n_rej, "n_graded": n_graded, "n_graded_pass": n_pass,
             "rejection_rate": n_rej / d if n else float("nan"),
             "graded_pass_rate": n_pass / d if n else float("nan"),
             "graded_fail_rate": (n_graded - n_pass) / d if n else float("nan"),
             "rejection_reasons": reasons, "denominator": "n_patterns (all items, rejected included)",
             "graded_census": census_summary(rows)}, rows)


def _rows_with_id(rows: List[Dict[str, Any]], sid: str) -> List[Dict[str, Any]]:
    for r in rows:   # keyed by sample id, design id kept in `design` (as protocols._rows_for_item)
        r["design"], r["pattern"] = r.get("pattern"), sid
    return rows


def t2_proxy(pattern: Pattern, graph: Optional[ConstraintGraph] = None) -> bool:
    """Seam-length part of T2 only (no corner continuity, dart or orphan checks). Used when ``sewable.check`` is
    unavailable; always labelled as a proxy in outputs, never reported as SewCheck T2."""
    return not any(r["status"] == "fail" for r in seam_rows(pattern, graph))


def relation_residual(pattern: Pattern, c: Constraint) -> Optional[float]:
    """Residual (mm) of one seam relation (seam_equal | ease | gather) or dart on ``pattern``; None for other types,
    inf for a dangling reference. Seam relations are measured on the seam line (D-025,
    `check.seamline.seam_line_residual`): plain |La - Lb|, ease max(0, La / (1 + r_max) - Lb, Lb - La), gather
    |La / r - Lb|."""
    try:
        if c.type in ("seam_equal", "ease", "gather"):
            La, Lb = pattern.edge(c.args["a"]).length(), pattern.edge(c.args["b"]).length()
            r = c.args.get("r") if c.type == "gather" else c.args.get("r_max")
            return float(seam_line_residual(c.type, La, Lb, r))
        if c.type == "dart":
            return float(abs(pattern.edge(c.args["leg1"]).length() - pattern.edge(c.args["leg2"]).length()))
    except (KeyError, IndexError):
        return float("inf")
    return None


def seam_relation_residuals(pattern: Pattern, graph: ConstraintGraph) -> Dict[str, float]:
    """Residual (mm) of every seam relation (seam_equal | ease | gather) and dart (:func:`relation_residual`);
    fallback when the solver's ``residuals`` is unavailable."""
    out: Dict[str, float] = {}
    for c in graph.constraints:
        r = relation_residual(pattern, c)
        if r is not None:
            out[c.id or f"c:{len(out)}"] = r
    return out


# ----------------------------------------------------------------------------------------------------------
# SewCheck report aggregation
# ----------------------------------------------------------------------------------------------------------
def report_items(report: Any) -> List[Dict[str, Any]]:
    """Normalise a SewCheck report (Report object, ``to_json()`` dict, or item list) into a list of item dicts."""
    if report is None:
        return []
    if hasattr(report, "items") and not isinstance(report, Mapping):
        items = report.items
    elif isinstance(report, Mapping):
        items = report.get("items", [])
    else:
        items = report
    out = []
    for it in items:
        if isinstance(it, Mapping):
            out.append(dict(it))
        elif hasattr(it, "to_dict"):
            out.append(it.to_dict())
        else:
            out.append({k: getattr(it, k, None) for k in ("level", "check", "status", "ids", "value", "threshold", "unit", "message")})
    return out


def level_status(report: Any, level: str) -> str:
    """'fail' | 'warn' | 'pass' | 'skip' | 'not_evaluated' for one level of a report."""
    its = [i for i in report_items(report) if i.get("level") == level]
    if not its:
        return "not_evaluated"
    st = {i.get("status") for i in its}
    for s in ("fail", "warn", "pass"):
        if s in st:
            return s
    return "skip"


def spr_from_report(report: Any, t0_fail_counts_as_fail: bool = True) -> bool:
    """SPR pass of one pattern: no fail at T1 or T2 (CONVENTIONS §5, §8.4).

    Uses ``report.spr()`` when the object provides it. For dicts, a T0 fail (which makes SewCheck skip T1/T2)
    counts as an SPR fail when ``t0_fail_counts_as_fail`` (default), so a structurally broken pattern never
    passes by omission."""
    if hasattr(report, "spr") and callable(getattr(report, "spr")):
        ok = bool(report.spr())
        if t0_fail_counts_as_fail and level_status(report, "T0") == "fail":
            return False
        return ok
    if t0_fail_counts_as_fail and level_status(report, "T0") == "fail":
        return False
    return level_status(report, "T1") != "fail" and level_status(report, "T2") != "fail"


def t2_from_report(report: Any, t0_fail_counts_as_fail: bool = True) -> bool:
    """T2 pass (primary endpoint of E1): no T2 fail, and T2 actually evaluated (a skipped T2 after a T0 fail is a fail)."""
    if t0_fail_counts_as_fail and level_status(report, "T0") == "fail":
        return False
    return level_status(report, "T2") != "fail"


def aggregate_spr(reports: Sequence[Any], strata: Optional[Sequence[Any]] = None, alpha: float = 0.05,
                  rejected: Optional[Sequence[bool]] = None) -> Dict[str, Any]:
    """SPR, T1 / T2 pass rates (Wilson CI) and failure counts per check over a set of reports, optionally per stratum.

    ``rejected`` (D-026, constrained predictions, :func:`schema_rejection`): a rejected pattern stays in the
    denominator and never passes SPR or T2; ``rejection_rate`` is reported beside them on the same ``n``."""
    from .stats import wilson_ci

    rej_all = [bool(x) for x in rejected] if rejected is not None else [False] * len(reports)

    def agg(reps: Sequence[Any], rej: Sequence[bool]) -> Dict[str, Any]:
        n = len(reps)
        spr = [spr_from_report(r) and not x for r, x in zip(reps, rej)]
        out: Dict[str, Any] = {"n": n, "n_spr": int(sum(spr)), "spr": float(np.mean(spr)) if n else float("nan")}
        if rejected is not None:
            out["n_rejected"] = int(sum(rej))
            out["rejection_rate"] = float(np.mean(rej)) if n else float("nan")
        out["spr_ci"] = wilson_ci(sum(spr), n, alpha) if n else (float("nan"), float("nan"))
        for lv in LEVELS:
            st = [level_status(r, lv) for r in reps]
            ev = [s for s in st if s != "not_evaluated"]
            out[f"{lv}_evaluated"] = len(ev)
            out[f"{lv}_pass_rate"] = float(np.mean([s != "fail" for s in ev])) if ev else float("nan")
        t2 = [t2_from_report(r) and not x for r, x in zip(reps, rej)]
        out["t2_pass_rate"] = float(np.mean(t2)) if n else float("nan")
        out["t2_ci"] = wilson_ci(sum(t2), n, alpha) if n else (float("nan"), float("nan"))
        checks: Dict[str, int] = {}
        for r in reps:
            for it in report_items(r):
                if it.get("status") == "fail":
                    key = f"{it.get('level')}:{it.get('check')}"
                    checks[key] = checks.get(key, 0) + 1
        out["fail_counts"] = dict(sorted(checks.items(), key=lambda kv: -kv[1]))
        return out

    res = {"all": agg(list(reports), rej_all)}
    if strata is not None:
        groups: Dict[Any, List[Any]] = {}
        for r, x, s in zip(reports, rej_all, strata):
            groups.setdefault(s, []).append((r, x))
        res["strata"] = {str(k): agg([r for r, _ in v], [x for _, x in v]) for k, v in groups.items()}
    return res


def run_sewcheck(pattern: Pattern, graph: Optional[ConstraintGraph] = None, **kw: Any) -> Tuple[Optional[Any], str]:
    """Run ``sewable.check.check_pattern`` if the package is importable. Returns (report or None, message)."""
    try:
        from sewable.check import check_pattern  # late import: written in parallel (agent C)
    except Exception as e:  # noqa: BLE001
        return None, f"sewable.check unavailable ({e.__class__.__name__}: {e})"
    try:
        return check_pattern(pattern, graph, **kw), "ok"
    except Exception as e:  # noqa: BLE001 - a checker crash on one pattern must not stop a batch
        return None, f"check_pattern raised {e.__class__.__name__}: {e}"
