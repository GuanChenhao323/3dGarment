"""Compile-time derivations: seam allowance (cut line), notches, grain line, piece text.

Everything here is DERIVED deterministically at export time from the sew-line geometry, the stitch
graph and the (optional) edge roles. None of it is ground truth; widths and rules are a configurable
profile (industry defaults, see CONVENTIONS.md §4 and r1_manufacturing_rules).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

from ..core.geometry import (polyline_offset, decimate_min_spacing, douglas_peucker, polygon_self_intersections,
                       polyline_length, unit, rot90)
from ..core.pattern import Pattern, Panel, Stitch, DEFAULT_SA_MM


@dataclass
class CompileProfile:
    units: str = "METRIC"              # ASTM D6673: METRIC (mm, 2 dp) | ENGLISH (in, 4 dp)
    curve_tol_mm: float = 0.1          # flattening chord tolerance (written to header 'Curve Tolerance')
    min_point_spacing_mm: float = 3.0  # Gerber: points >= 3 mm apart
    sa_by_role: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SA_MM))
    miter_limit: float = 2.4           # Seamly2D ByLength default
    notch_min_seam_mm: float = 120.0   # no notches on short seams
    notch_two_seam_mm: float = 450.0   # two notches (thirds) above this
    notch_depth_mm: float = 5.0        # slit depth
    notch_type: str = "slit"           # slit (layer 4) | V (layer 4, width = 2*depth)
    grain_mode: str = "two_way"        # two_way | one_way
    style_name: str = "sewable"
    author: str = "sewable"
    sample_size: str = "M"


@dataclass
class PieceGeometry:
    name: str
    sew: np.ndarray                 # (N,2) closed sew-line polyline (first point not repeated)
    cut: np.ndarray                 # (M,2) closed cut-line polyline
    seg_edge: np.ndarray            # for each sew segment i (sew[i]->sew[i+1]) the originating edge index
    notches: List[Dict[str, Any]]   # {'xy': (x,y), 'angle_deg': a, 'depth_mm': d, 'stitch': k, 'pair': j}
    grain: Tuple[np.ndarray, np.ndarray]
    text: Dict[str, str]
    cut_self_intersections: List[Tuple[int, int]]
    sa_per_edge: List[float]


def flatten_panel(panel: Panel, tol: float, min_spacing: float) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
    """Flatten the sew line edge by edge. Returns (sew polyline, segment->edge map, per-edge polylines)."""
    parts, seg_edge, per_edge = [], [], []
    for i, e in enumerate(panel.edges):
        poly = e.flatten(tol)
        poly = douglas_peucker(poly, tol)
        poly = decimate_min_spacing(poly, min_spacing)
        per_edge.append(poly)
        parts.append(poly[:-1])
        seg_edge += [i] * (len(poly) - 1)
    return np.vstack(parts), np.asarray(seg_edge), per_edge


def _point_at_arclength(poly: np.ndarray, s: float) -> Tuple[np.ndarray, np.ndarray]:
    """Point and unit tangent at arc length s along an open polyline."""
    seg = np.diff(poly, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(L)])
    s = min(max(s, 0.0), cum[-1])
    i = int(np.searchsorted(cum, s, side="right") - 1)
    i = min(max(i, 0), len(L) - 1)
    t = (s - cum[i]) / L[i] if L[i] > 1e-12 else 0.0
    return poly[i] + t * seg[i], unit(seg[i])


def _notch_positions(L: float, prof: CompileProfile) -> List[float]:
    if L < prof.notch_min_seam_mm:
        return []
    if L < prof.notch_two_seam_mm:
        return [0.5 * L]
    return [L / 3.0, 2.0 * L / 3.0]


def derive_notches(p: Pattern, per_edge_polys: Dict[str, List[np.ndarray]], prof: CompileProfile,
                   sa_lookup) -> Dict[str, List[Dict[str, Any]]]:
    """Notch pairs at equal arc length (plain) or proportional arc length (ease/gather) along each stitch.
    Notches are placed on the CUT line (sew-line point pushed outward by the local allowance)."""
    out: Dict[str, List[Dict[str, Any]]] = {name: [] for name in p.panels}
    for k, s in enumerate(p.stitches):
        if s.a[0] == s.b[0]:
            continue  # dart: notch at dart legs is a different rule (TODO)
        try:
            pa, pb = per_edge_polys[s.a[0]][s.a[1]], per_edge_polys[s.b[0]][s.b[1]]
        except (KeyError, IndexError):
            continue
        La, Lb = polyline_length(pa), polyline_length(pb)
        for j, sa_pos in enumerate(_notch_positions(min(La, Lb), prof)):
            frac = sa_pos / La if La > 0 else 0.0
            for side, poly, Lside, name, ei in ((0, pa, La, s.a[0], s.a[1]), (1, pb, Lb, s.b[0], s.b[1])):
                if s.type == "plain" or s.type == "unknown":
                    pos = sa_pos if side == 0 else sa_pos  # equal arc length from the matched start
                else:
                    pos = frac * Lside  # proportional along eased/gathered seam
                if side == 1 and s.flip:
                    pos = Lside - pos  # start of a matches end of b
                xy, tan = _point_at_arclength(poly, pos)
                nrm = -rot90(tan)  # outward (right of travel) for CCW loops
                width = sa_lookup(name, ei)
                out[name].append({"xy": (xy + width * nrm).tolist(), "angle_deg": math.degrees(math.atan2(nrm[1], nrm[0])),
                                  "depth_mm": prof.notch_depth_mm, "stitch": k, "pair": j, "edge": ei,
                                  "type": prof.notch_type})
    return out


def compile_pattern(p: Pattern, prof: Optional[CompileProfile] = None) -> Dict[str, PieceGeometry]:
    prof = prof or CompileProfile()
    pieces: Dict[str, PieceGeometry] = {}
    per_edge_all: Dict[str, List[np.ndarray]] = {}
    flat: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name, pan in p.panels.items():
        sew, seg_edge, per_edge = flatten_panel(pan, prof.curve_tol_mm, prof.min_point_spacing_mm)
        per_edge_all[name] = per_edge
        flat[name] = (sew, seg_edge)

    def sa_lookup(name: str, ei: int) -> float:
        pan = p.panels[name]
        v = pan.sa_mm[ei]
        if v is not None:
            return float(v)
        return float(prof.sa_by_role.get(pan.roles[ei], prof.sa_by_role.get("unknown", 10.0)))

    notches = derive_notches(p, per_edge_all, prof, sa_lookup)
    for name, pan in p.panels.items():
        sew, seg_edge = flat[name]
        sa_edges = [sa_lookup(name, i) for i in range(pan.n_edges())]
        widths = np.asarray([sa_edges[e] for e in seg_edge], dtype=float)
        cut = polyline_offset(sew, widths, prof.miter_limit)
        xs = polygon_self_intersections(cut) if len(cut) >= 4 else []
        lo, hi = sew.min(axis=0), sew.max(axis=0)
        cx = 0.5 * (lo[0] + hi[0])
        gy0, gy1 = lo[1] + 0.2 * (hi[1] - lo[1]), lo[1] + 0.8 * (hi[1] - lo[1])
        grain = (np.array([cx, gy0]), np.array([cx, gy1]))
        text = {"Piece Name": name[:20], "Quantity": "1", "Rotation": "0" if prof.grain_mode == "one_way" else "180",
                "Flip": "N", "Tilt": "0", "Fold": "N", "Material": pan.meta.get("material", "shell")}
        pieces[name] = PieceGeometry(name, sew, cut, seg_edge, notches.get(name, []), grain, text, xs, sa_edges)
    return pieces
