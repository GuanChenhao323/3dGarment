"""T1 cut geometry: per panel, things a cutter or a CAD importer cannot handle.

closure, degenerate edges / control points, micro segments, area, orientation, self-intersection, spikes and
lift-and-plunge corners (tangent angles at panel vertices), sliver width, unit plausibility.
"""
from __future__ import annotations

import math

import numpy as np

from ..core.geometry import cross2, decimate_min_spacing, unit
from ..core.pattern import Pattern
from ..compile import geom
from .config import CheckConfig
from .report import Report

L = "T1"


def vertex_angle(e_in, e_out) -> float:
    """Interior angle (deg) at the vertex joining e_in (ending) and e_out (starting) of a CCW loop."""
    a = -unit(np.asarray(e_in.deriv(1.0), float).reshape(2))
    b = unit(np.asarray(e_out.deriv(0.0), float).reshape(2))
    ang = math.degrees(math.atan2(cross2(b, a), float(np.dot(b, a))))
    return ang + 360.0 if ang < 0 else ang


def check_t1(p: Pattern, rep: Report, cfg: CheckConfig) -> None:
    for name, pan in p.panels.items():
        n_fail0 = len(rep.failures(L))
        V = pan.vertices
        # closure: every edge's geometry must start/end at its vertices
        worst = 0.0
        for e, (i, j) in zip(pan.edges, pan.endpoints):
            worst = max(worst, float(np.linalg.norm(e.start - V[i])), float(np.linalg.norm(e.end - V[j])))
        if worst > cfg.closure_tol_mm:
            rep.add(L, "closure", "fail", {"panel": name}, worst, cfg.closure_tol_mm, "mm",
                    "edge geometry does not meet its vertices (gap in the outline)")
        for i, e in enumerate(pan.edges):
            Le = e.length()
            if Le < cfg.min_edge_len_mm:
                rep.add(L, "degenerate_edge", "fail", {"panel": name, "edge": i}, Le, cfg.min_edge_len_mm, "mm",
                        "edge shorter than minimum")
            elif Le < cfg.min_vertex_spacing_mm:
                rep.add(L, "micro_segment", "warn", {"panel": name, "edge": i}, Le, cfg.min_vertex_spacing_mm, "mm",
                        "edge shorter than cutter point spacing")
            if e.kind in ("quadratic", "cubic"):
                for c in e.pts[1:-1]:
                    if min(np.linalg.norm(c - e.start), np.linalg.norm(c - e.end)) < cfg.degenerate_ctrl_mm:
                        rep.add(L, "degenerate_ctrl", "warn", {"panel": name, "edge": i},
                                message="control point coincides with an endpoint (tangent undefined)")
                        break
        try:
            outline = pan.outline(cfg.flatten_tol_mm)
        except Exception as ex:  # noqa: BLE001
            rep.add(L, "flatten_error", "fail", {"panel": name}, message=str(ex))
            continue
        ext = outline.max(axis=0) - outline.min(axis=0)
        if max(ext) < cfg.min_extent_mm or max(ext) > cfg.max_extent_mm:
            rep.add(L, "unit_extent", "fail", {"panel": name}, float(max(ext)), cfg.max_extent_mm, "mm",
                    "panel extent outside plausible range (unit error?)")
        area = geom.signed_area(outline)
        if abs(area) < cfg.min_panel_area_mm2:
            rep.add(L, "tiny_panel", "fail", {"panel": name}, abs(area), cfg.min_panel_area_mm2, "mm2", "panel area below minimum")
        if area < 0:
            rep.add(L, "orientation_cw", "fail", {"panel": name}, area, 0.0, "mm2", "panel loop is clockwise (must be CCW)")
        dec = decimate_min_spacing(np.vstack([outline, outline[:1]]), 1.0)[:-1]
        xs = geom.self_intersections(dec, True)
        if xs:
            rep.add(L, "self_intersection", "fail", {"panel": name, "segments": [[i, j] for i, j, _ in xs[:5]]},
                    len(xs), 0, "", "outline self-intersects")
        n = pan.n_edges()
        for k in range(n):
            ang = vertex_angle(pan.edges[k - 1], pan.edges[k])
            ids = {"panel": name, "vertex": int(pan.endpoints[k][0])}
            if ang < cfg.spike_angle_deg:
                rep.add(L, "spike", "fail", ids, ang, cfg.spike_angle_deg, "deg", "interior angle too sharp to cut")
            elif ang <= cfg.lift_plunge_angle_deg:
                rep.add(L, "lift_plunge", "warn", ids, ang, cfg.lift_plunge_angle_deg, "deg",
                        "acute corner forces lift-and-plunge on the cutter")
        dec3 = decimate_min_spacing(np.vstack([outline, outline[:1]]), cfg.min_vertex_spacing_mm)[:-1]
        if 6 <= len(dec3) <= 600 and not xs:
            w = geom.min_feature_width(dec3, skip_neighbors=2, skip_arclen=2.0 * cfg.min_feature_width_mm)
            if w < cfg.min_feature_width_mm:
                rep.add(L, "narrow_feature", "warn", {"panel": name}, w, cfg.min_feature_width_mm, "mm",
                        "sliver-like region narrower than threshold")
        if len(rep.failures(L)) == n_fail0:
            rep.add(L, "panel_geometry", "pass", {"panel": name}, abs(area), None, "mm2")
