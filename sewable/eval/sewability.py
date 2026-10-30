"""Sewability aggregation (SPR over SewCheck reports) and the seam census (E0 tool).

SewCheck itself lives in ``sewable.check`` (agent C). This module only aggregates its reports and measures seam
lengths, so it works with either a ``sewable.check.Report`` object or a plain report dict / item list in the
format of CONVENTIONS.md §5. ``sewable.check`` is imported late and is optional.

Seam census: for every stitch, the two sew-line arc lengths, |ΔL|, the declared intent (from the constraint graph,
else from ``stitch.type``; never inferred from the measured ratio, CONVENTIONS §3) and the status under the
CONVENTIONS §4 thresholds. Plain seams (seam_equal, or plain/unknown stitches) are summarised as the distribution
of |ΔL| and the fractions beyond 1 mm and 3 mm. This is the instrument of the E0 go criterion "free-form
generators show ≥ 10 % of plain seams beyond 3 mm while ground truth shows < 2 %".
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from sewable.core import ConstraintGraph, Pattern, EASE_STRICT, GATHER_MIN

__all__ = ["PLAIN_PASS_MM", "PLAIN_FAIL_MM", "seam_rows", "seam_census", "census_summary", "t2_proxy",
           "seam_relation_residuals", "report_items", "level_status", "spr_from_report", "t2_from_report",
           "aggregate_spr", "run_sewcheck"]

PLAIN_PASS_MM = 1.0   # CONVENTIONS §4: plain |ΔL| <= 1 mm pass
PLAIN_FAIL_MM = 3.0   # <= 3 mm warn, > 3 mm fail
EASE_LOOSE = 0.08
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


def seam_rows(pattern: Pattern, graph: Optional[ConstraintGraph] = None, source: str = "",
              ease_r_max: float = EASE_STRICT) -> List[Dict[str, Any]]:
    """One row per stitch: lengths, |ΔL|, declared intent and its source, CONVENTIONS §4 status."""
    rows = []
    for k, s in enumerate(pattern.stitches):
        row: Dict[str, Any] = {"source": source, "pattern": pattern.name, "stitch": k,
                               "a": f"{s.a[0]}:{s.a[1]}", "b": f"{s.b[0]}:{s.b[1]}", "same_panel": s.a[0] == s.b[0]}
        try:
            La, Lb = float(pattern.edge(s.a).length()), float(pattern.edge(s.b).length())
        except (KeyError, IndexError) as e:
            row.update({"La_mm": np.nan, "Lb_mm": np.nan, "dL_mm": np.nan, "ratio": np.nan, "intent": "invalid",
                        "intent_source": "invalid_ref", "status": "fail", "error": repr(e)})
            rows.append(row)
            continue
        c = _relation_for(graph, s.a, s.b)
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
        if intent == "plain":
            status = "pass" if dL <= PLAIN_PASS_MM else ("warn" if dL <= PLAIN_FAIL_MM else "fail")
            resid = dL
        elif intent == "ease":
            rmax = r_decl if np.isfinite(r_decl) else ease_r_max
            status = "pass" if ratio <= rmax + 1e-9 else ("warn" if ratio <= EASE_LOOSE else "fail")
            resid = max(0.0, hi - (1 + rmax) * lo)
        else:  # gather
            status = "pass" if ratio >= GATHER_MIN - 1e-9 else "fail"
            resid = abs(hi - r_decl * lo) if np.isfinite(r_decl) else np.nan
        row.update({"La_mm": La, "Lb_mm": Lb, "dL_mm": dL, "ratio": ratio, "intent": intent, "intent_source": src,
                    "declared_r": r_decl, "residual_mm": resid, "status": status,
                    "intent_missing": src == "missing"})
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
    return out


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


def t2_proxy(pattern: Pattern, graph: Optional[ConstraintGraph] = None) -> bool:
    """Seam-length part of T2 only (no corner continuity, dart or orphan checks). Used when ``sewable.check`` is
    unavailable; always labelled as a proxy in outputs, never reported as SewCheck T2."""
    return not any(r["status"] == "fail" for r in seam_rows(pattern, graph))


def seam_relation_residuals(pattern: Pattern, graph: ConstraintGraph) -> Dict[str, float]:
    """Residual (mm) of every seam relation (seam_equal | ease | gather) and dart; fallback when the solver's
    ``residuals`` is unavailable. ease: violation of len(long) <= (1 + r_max) len(short) and len(long) >= len(short)."""
    out: Dict[str, float] = {}
    for c in graph.constraints:
        try:
            if c.type in ("seam_equal", "ease", "gather"):
                La, Lb = pattern.edge(c.args["a"]).length(), pattern.edge(c.args["b"]).length()
                if c.type == "seam_equal":
                    r = abs(La - Lb)
                elif c.type == "gather":
                    r = abs(La - float(c.args["r"]) * Lb)
                else:
                    r = max(0.0, La - (1 + float(c.args["r_max"])) * Lb, Lb - La)
            elif c.type == "dart":
                r = abs(pattern.edge(c.args["leg1"]).length() - pattern.edge(c.args["leg2"]).length())
            else:
                continue
        except (KeyError, IndexError):
            r = float("inf")
        out[c.id or f"c:{len(out)}"] = float(r)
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


def aggregate_spr(reports: Sequence[Any], strata: Optional[Sequence[Any]] = None, alpha: float = 0.05) -> Dict[str, Any]:
    """SPR, T1 / T2 pass rates (Wilson CI) and failure counts per check over a set of reports, optionally per stratum."""
    from .stats import wilson_ci

    def agg(reps: Sequence[Any]) -> Dict[str, Any]:
        n = len(reps)
        spr = [spr_from_report(r) for r in reps]
        out: Dict[str, Any] = {"n": n, "n_spr": int(sum(spr)), "spr": float(np.mean(spr)) if n else float("nan")}
        out["spr_ci"] = wilson_ci(sum(spr), n, alpha) if n else (float("nan"), float("nan"))
        for lv in LEVELS:
            st = [level_status(r, lv) for r in reps]
            ev = [s for s in st if s != "not_evaluated"]
            out[f"{lv}_evaluated"] = len(ev)
            out[f"{lv}_pass_rate"] = float(np.mean([s != "fail" for s in ev])) if ev else float("nan")
        t2 = [t2_from_report(r) for r in reps]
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

    res = {"all": agg(list(reports))}
    if strata is not None:
        groups: Dict[Any, List[Any]] = {}
        for r, s in zip(reports, strata):
            groups.setdefault(s, []).append(r)
        res["strata"] = {str(k): agg(v) for k, v in groups.items()}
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
