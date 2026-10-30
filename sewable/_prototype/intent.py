"""Stitch intent (plain / ease / gather) for GROUND-TRUTH patterns.

Rule (CONVENTIONS §3): intent is never read off the measured length ratio and then used to excuse
that same ratio. For GarmentCode-generated data the intent comes from the PROGRAM:

  * exact path (team task W2-3, needs sample lineage + pygarment): walk the component tree and
    mark the interfaces declared with a ruffle/gather factor -> `intent_source='program'`.
  * fallback implemented here: read the design parameter dict shipped with the sample
    (design_params.yaml / spec 'parameters'), collect every ruffle-type factor R > 1, and label a
    stitch `gather` only if its measured ratio matches one of the DECLARED factors (±5%).
    A mismatch that matches no declared factor stays `unknown` and is recorded as unexplained —
    i.e. it counts against the pattern, not for it. -> `intent_source='program-heuristic'`.

Generated (non-GT) patterns: the model declares `type`; nothing here touches them.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Tuple

from ..core.pattern import Pattern

RUFFLE_KEYS = ("ruffle", "gather", "top_ruffle", "bottom_ruffle", "ruffle_factor")


def _walk(d: Any, path: Tuple[str, ...] = ()) -> Iterable[Tuple[Tuple[str, ...], Any]]:
    if isinstance(d, dict):
        if "v" in d and not isinstance(d["v"], dict):   # GarmentCode leaf {'v': value, 'range':..., 'type':...}
            yield path, d["v"]
            return
        for k, v in d.items():
            yield from _walk(v, path + (str(k),))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _walk(v, path + (str(i),))
    else:
        yield path, d


def declared_ruffle_factors(design: Dict[str, Any]) -> List[Tuple[str, float]]:
    out = []
    for path, v in _walk(design):
        if not path:
            continue
        key = path[-1].lower()
        if any(k in key for k in RUFFLE_KEYS):
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv > 1.03:
                out.append((".".join(path), fv))
    return out


def annotate_intent_from_design(p: Pattern, design: Dict[str, Any] | None = None, tol: float = 0.05) -> Dict[str, Any]:
    """Set stitch.type for GT patterns from declared ruffle factors. Returns a summary."""
    design = design if design is not None else p.meta.get("design", {}) or {}
    factors = declared_ruffle_factors(design)
    n_gather = n_plain = n_unexplained = 0
    for s in p.stitches:
        try:
            La, Lb = p.edge(s.a).length(), p.edge(s.b).length()
        except (KeyError, IndexError):
            continue
        ratio = max(La, Lb) / max(min(La, Lb), 1e-9)
        if ratio <= 1.01:
            s.type, s.intent_source = "plain", "program-heuristic"
            n_plain += 1
            continue
        match = [f for (_, f) in factors if abs(ratio - f) / f <= tol]
        if match:
            s.type, s.intent_source = "gather", "program-heuristic"
            s.meta["declared_factor"] = match[0]
            n_gather += 1
        else:
            s.type, s.intent_source = "unknown", "none"
            s.meta["unexplained_ratio"] = ratio
            n_unexplained += 1
    summary = {"declared_factors": factors, "n_plain": n_plain, "n_gather": n_gather, "n_unexplained": n_unexplained}
    p.meta["intent_summary"] = summary
    return summary
