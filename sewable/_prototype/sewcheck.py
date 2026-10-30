"""SewCheck: deterministic, simulation-free sewability checks (T0 structure, T1 geometry, T2 sewability).

Every finding is an Item {level, check, status, ids, value, threshold, unit, message}.
Thresholds live in CheckConfig (defaults documented in CONVENTIONS.md §4 with sources).

Intent rule (CONVENTIONS §3): a stitch's `type` is INTENT (program-derived or model-declared). It is
never inferred here from the measured length ratio. Unknown intent is scored as `plain` and flagged.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.geometry import cross2, (polygon_self_intersections, interior_angles_deg, min_feature_width, decimate_min_spacing,
                       signed_area, unit)
from ..core.pattern import Pattern, Panel, Stitch


@dataclass
class CheckConfig:
    # T1 geometry
    closure_tol_mm: float = 0.1
    min_edge_len_mm: float = 1.0
    min_vertex_spacing_mm: float = 3.0        # Gerber cutter: points >= 3 mm apart
    spike_angle_deg: float = 20.0             # < 20° interior angle = spike (fail)
    lift_plunge_angle_deg: float = 45.0       # <= 45° interior angle forces lift-and-plunge (warn)
    min_panel_area_mm2: float = 400.0
    min_feature_width_mm: float = 10.0        # sliver warning
    degenerate_ctrl_mm: float = 0.5
    flatten_tol_mm: float = 0.1
    # T2 sewability
    plain_pass_mm: float = 1.0
    plain_warn_mm: float = 3.0                # CLO "Check Sewing Length" UI default
    ease_strict_ratio: float = 0.03           # industry woven sleeve-cap ease
    ease_loose_ratio: float = 0.08            # textbook upper range
    gather_min_ratio: float = 0.10
    dart_leg_tol_mm: float = 1.0
    corner_tol_mm: float = 0.5


@dataclass
class Item:
    level: str
    check: str
    status: str                      # pass | warn | fail | skip
    ids: Dict[str, Any] = field(default_factory=dict)
    value: Optional[float] = None
    threshold: Optional[float] = None
    unit: str = ""
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d


@dataclass
class Report:
    pattern: str
    items: List[Item] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def add(self, *a, **k) -> Item:
        it = Item(*a, **k)
        self.items.append(it)
        return it

    def by_level(self, level: str) -> List[Item]:
        return [i for i in self.items if i.level == level]

    def failures(self, level: Optional[str] = None) -> List[Item]:
        return [i for i in self.items if i.status == "fail" and (level is None or i.level == level)]

    def warnings(self, level: Optional[str] = None) -> List[Item]:
        return [i for i in self.items if i.status == "warn" and (level is None or i.level == level)]

    def passed(self, level: str) -> bool:
        return not self.failures(level)

    def spr(self) -> bool:
        """Sewability pass: no T0/T1/T2 failures."""
        return self.passed("T0") and self.passed("T1") and self.passed("T2")

    def summary(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"pattern": self.pattern, "spr": self.spr()}
        for lv in ("T0", "T1", "T2"):
            its = self.by_level(lv)
            out[lv] = {"pass": self.passed(lv), "n_fail": len(self.failures(lv)), "n_warn": len(self.warnings(lv)),
                       "fail_checks": sorted({i.check for i in self.failures(lv)})}
        out.update({k: v for k, v in self.meta.items()})
        return out

    def to_json(self) -> Dict[str, Any]:
        return {"pattern": self.pattern, "summary": self.summary(), "items": [i.to_dict() for i in self.items]}

    def __str__(self) -> str:
        s = self.summary()
        lines = [f"[{self.pattern}] SPR={'PASS' if s['spr'] else 'FAIL'}"]
        for it in self.items:
            if it.status in ("fail", "warn"):
                v = f" {it.value:.2f}{it.unit}" if it.value is not None else ""
                lines.append(f"  {it.level} {it.status.upper():4s} {it.check:24s}{v}  {it.message}  {it.ids}")
        return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
def _vertex_tangent_angle(e_in, e_out) -> float:
    """Interior turning angle (deg) at the vertex joining e_in (ending) and e_out (starting), CCW loop."""
    a = -unit(np.asarray(e_in.deriv(1.0), dtype=float))   # pointing back along incoming edge
    b = unit(np.asarray(e_out.deriv(0.0), dtype=float))   # pointing along outgoing edge
    ang = math.degrees(math.atan2(float(cross2(b, a)), float(np.dot(b, a))))
    if ang < 0:
        ang += 360.0
    return ang


def check_t0(p: Pattern, rep: Report, cfg: CheckConfig) -> bool:
    ok = True
    if not p.panels:
        rep.add("T0", "no_panels", "fail", message="pattern has no panels")
        return False
    for name, pan in p.panels.items():
        if pan.n_edges() < 3:
            rep.add("T0", "too_few_edges", "fail", {"panel": name}, pan.n_edges(), 3, "", "panel loop needs >= 3 edges")
            ok = False
        if not pan.is_loop():
            rep.add("T0", "open_loop", "fail", {"panel": name}, message="edges do not form a closed loop")
            ok = False
    seen: Dict[Tuple[str, int], int] = {}
    pairs = set()
    for k, s in enumerate(p.stitches):
        for side in (s.a, s.b):
            pn, ei = side
            if pn not in p.panels or not (0 <= ei < p.panels[pn].n_edges()):
                rep.add("T0", "bad_stitch_ref", "fail", {"stitch": k, "ref": list(side)}, message="stitch references a missing panel/edge")
                ok = False
                continue
            seen[(pn, ei)] = seen.get((pn, ei), 0) + 1
        if tuple(s.a) == tuple(s.b):
            rep.add("T0", "self_stitch", "fail", {"stitch": k}, message="edge stitched to itself")
            ok = False
        key = tuple(sorted([tuple(s.a), tuple(s.b)]))
        if key in pairs:
            rep.add("T0", "duplicate_stitch", "fail", {"stitch": k}, message="same edge pair stitched twice")
            ok = False
        pairs.add(key)
    for ref, cnt in seen.items():
        if cnt > 1:
            rep.add("T0", "multi_stitch_edge", "warn", {"ref": list(ref)}, cnt, 1, "", "edge participates in >1 stitch (multi-layer?)")
    return ok


def check_t1(p: Pattern, rep: Report, cfg: CheckConfig) -> None:
    for name, pan in p.panels.items():
        # degenerate edges / control points
        for i, e in enumerate(pan.edges):
            L = e.length()
            if L < cfg.min_edge_len_mm:
                rep.add("T1", "degenerate_edge", "fail", {"panel": name, "edge": i}, L, cfg.min_edge_len_mm, "mm", "edge shorter than minimum")
            if e.kind in ("quadratic", "cubic"):
                for c in e.pts[1:-1]:
                    if min(np.linalg.norm(c - e.start), np.linalg.norm(c - e.end)) < cfg.degenerate_ctrl_mm:
                        rep.add("T1", "degenerate_ctrl", "warn", {"panel": name, "edge": i}, message="control point coincides with endpoint")
                        break
        # vertex spacing (original vertices)
        V = pan.vertices
        for i, j in pan.endpoints:
            d = float(np.linalg.norm(V[j] - V[i]))
            if d < cfg.min_vertex_spacing_mm and d >= cfg.min_edge_len_mm:
                rep.add("T1", "micro_segment", "warn", {"panel": name, "vertices": [int(i), int(j)]}, d, cfg.min_vertex_spacing_mm, "mm", "vertices closer than cutter point spacing")
        # outline-based checks
        try:
            outline = pan.outline(cfg.flatten_tol_mm)
        except Exception as ex:  # pragma: no cover
            rep.add("T1", "flatten_error", "fail", {"panel": name}, message=str(ex))
            continue
        area = signed_area(outline)
        if abs(area) < cfg.min_panel_area_mm2:
            rep.add("T1", "tiny_panel", "fail", {"panel": name}, abs(area), cfg.min_panel_area_mm2, "mm2", "panel area below minimum")
        if area < 0:
            rep.add("T1", "orientation_cw", "fail", {"panel": name}, area, 0, "mm2", "panel loop is clockwise (should be CCW)")
        dec = decimate_min_spacing(np.vstack([outline, outline[:1]]), 1.0)[:-1]
        xs = polygon_self_intersections(dec)
        if xs:
            rep.add("T1", "self_intersection", "fail", {"panel": name, "segments": xs[:5]}, len(xs), 0, "", "outline self-intersects")
        # corner angles at panel vertices (edge tangents)
        n = pan.n_edges()
        for k in range(n):
            e_in, e_out = pan.edges[k - 1], pan.edges[k]
            ang = _vertex_tangent_angle(e_in, e_out)
            if ang < cfg.spike_angle_deg:
                rep.add("T1", "spike", "fail", {"panel": name, "vertex": int(pan.endpoints[k][0])}, ang, cfg.spike_angle_deg, "deg", "interior angle too sharp to cut")
            elif ang <= cfg.lift_plunge_angle_deg:
                rep.add("T1", "lift_plunge", "warn", {"panel": name, "vertex": int(pan.endpoints[k][0])}, ang, cfg.lift_plunge_angle_deg, "deg", "acute corner forces lift-and-plunge on the cutter")
        # narrow features
        if len(dec) >= 6 and len(dec) <= 400:
            w = min_feature_width(dec, skip_neighbors=2)
            if w < cfg.min_feature_width_mm:
                rep.add("T1", "narrow_feature", "warn", {"panel": name}, w, cfg.min_feature_width_mm, "mm", "sliver-like region narrower than threshold")


def resolve_type(s: Stitch) -> Tuple[str, bool]:
    """Return (type_used, intent_missing)."""
    if s.type in ("plain", "ease", "gather"):
        return s.type, False
    return "plain", True


def _corresponding_vertex(stitch: Stitch, side: Tuple[str, int], at_end: bool, p: Pattern) -> Tuple[str, int]:
    """Vertex index on the partner panel corresponding to the start/end of `side`'s edge."""
    other = stitch.other(side)
    pan = p.panels[other[0]]
    i, j = pan.endpoints[other[1]]
    # flip=False: start<->start ; flip=True: start<->end
    if not stitch.flip:
        return other[0], (j if at_end else i)
    return other[0], (i if at_end else j)


def check_t2(p: Pattern, rep: Report, cfg: CheckConfig) -> None:
    stitched = p.stitched_edges()
    intent_missing = 0
    for k, s in enumerate(p.stitches):
        try:
            ea, eb = p.edge(s.a), p.edge(s.b)
        except (KeyError, IndexError):
            continue
        La, Lb = ea.length(), eb.length()
        dL = abs(La - Lb)
        ratio = (max(La, Lb) / max(min(La, Lb), 1e-9)) - 1.0
        t, missing = resolve_type(s)
        intent_missing += int(missing)
        ids = {"stitch": k, "a": list(s.a), "b": list(s.b), "type": t, "La": round(La, 2), "Lb": round(Lb, 2)}
        is_dart = s.a[0] == s.b[0]
        if is_dart:
            st = "pass" if dL <= cfg.dart_leg_tol_mm else "fail"
            rep.add("T2", "dart_leg_length", st, ids, dL, cfg.dart_leg_tol_mm, "mm", "dart legs differ" if st == "fail" else "")
            continue
        if t == "plain":
            if dL <= cfg.plain_pass_mm:
                rep.add("T2", "seam_length", "pass", ids, dL, cfg.plain_pass_mm, "mm")
            elif dL <= cfg.plain_warn_mm:
                rep.add("T2", "seam_length", "warn", ids, dL, cfg.plain_warn_mm, "mm", "seam lengths differ beyond 1 mm")
            else:
                rep.add("T2", "seam_length", "fail", ids, dL, cfg.plain_warn_mm, "mm", "seam lengths differ beyond practitioner tolerance")
        elif t == "ease":
            if dL <= cfg.plain_pass_mm or ratio <= cfg.ease_strict_ratio:
                rep.add("T2", "ease_ratio", "pass", ids, ratio, cfg.ease_strict_ratio, "")
            elif ratio <= cfg.ease_loose_ratio:
                rep.add("T2", "ease_ratio", "warn", ids, ratio, cfg.ease_loose_ratio, "", "ease above industry range, within textbook range")
            else:
                rep.add("T2", "ease_ratio", "fail", ids, ratio, cfg.ease_loose_ratio, "", "declared ease exceeds what can be eased in")
        elif t == "gather":
            if ratio >= cfg.gather_min_ratio:
                rep.add("T2", "gather_ratio", "pass", ids, ratio, cfg.gather_min_ratio, "")
            elif ratio >= cfg.ease_strict_ratio:
                rep.add("T2", "gather_ratio", "warn", ids, ratio, cfg.gather_min_ratio, "", "declared gather but ratio below 10%")
            else:
                rep.add("T2", "gather_ratio", "warn", ids, ratio, cfg.gather_min_ratio, "", "declared gather but edges are (nearly) equal")
    if intent_missing:
        rep.add("T2", "intent_missing", "warn", {}, intent_missing, 0, "", "stitches without declared intent were scored as plain")
    # orphan panels / role consistency
    if len(p.panels) > 1:
        for name, pan in p.panels.items():
            if not any((name, i) in stitched for i in range(pan.n_edges())):
                rep.add("T2", "orphan_panel", "warn", {"panel": name}, message="panel has no stitched edge")
    for name, pan in p.panels.items():
        for i, role in enumerate(pan.roles):
            st = (name, i) in stitched
            if role == "seam" and not st:
                rep.add("T2", "seam_unstitched", "warn", {"panel": name, "edge": i}, message="edge declared seam but not stitched")
            if role in ("hem", "fold") and st:
                rep.add("T2", "stitched_hem", "warn", {"panel": name, "edge": i}, message=f"edge declared {role} but stitched")
    # corner continuity: adjacent stitched edges whose partners lie on the same panel must meet at one vertex
    for name, pan in p.panels.items():
        n = pan.n_edges()
        for k in range(n):
            e_in, e_out = (name, (k - 1) % n), (name, k)
            if e_in not in stitched or e_out not in stitched:
                continue
            s_in, s_out = p.stitches[stitched[e_in][0]], p.stitches[stitched[e_out][0]]
            pn_in, v_in = _corresponding_vertex(s_in, e_in, at_end=True, p=p)
            pn_out, v_out = _corresponding_vertex(s_out, e_out, at_end=False, p=p)
            if pn_in != pn_out:
                continue  # three-way corner; cannot judge in 2D here
            q = p.panels[pn_in]
            d = float(np.linalg.norm(q.vertices[v_in] - q.vertices[v_out]))
            if d > cfg.corner_tol_mm:
                rep.add("T2", "corner_discontinuity", "warn", {"panel": name, "vertex": int(pan.endpoints[k][0]), "partner": pn_in},
                        d, cfg.corner_tol_mm, "mm", "adjacent seams do not meet at a common partner vertex (check flip)")


def check_pattern(p: Pattern, cfg: Optional[CheckConfig] = None) -> Report:
    cfg = cfg or CheckConfig()
    rep = Report(p.name)
    if check_t0(p, rep, cfg):
        check_t1(p, rep, cfg)
        check_t2(p, rep, cfg)
    else:
        rep.add("T1", "skipped", "skip", message="T0 failed")
        rep.add("T2", "skipped", "skip", message="T0 failed")
    rep.meta["n_panels"] = len(p.panels)
    rep.meta["n_stitches"] = len(p.stitches)
    return rep


def seam_table(p: Pattern) -> List[Dict[str, Any]]:
    """Per-stitch table used by the spike scripts (lengths, mismatch, declared type)."""
    rows = []
    for k, s in enumerate(p.stitches):
        try:
            ea, eb = p.edge(s.a), p.edge(s.b)
        except (KeyError, IndexError):
            continue
        La, Lb = ea.length(), eb.length()
        rows.append({"pattern": p.name, "stitch": k, "a": f"{s.a[0]}:{s.a[1]}", "b": f"{s.b[0]}:{s.b[1]}",
                     "La_mm": La, "Lb_mm": Lb, "dL_mm": abs(La - Lb),
                     "ratio": max(La, Lb) / max(min(La, Lb), 1e-9) - 1.0,
                     "type": s.type, "intent_source": s.intent_source, "dart": s.a[0] == s.b[0]})
    return rows
