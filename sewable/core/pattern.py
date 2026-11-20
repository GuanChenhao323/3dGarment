"""GSL-M-lite data model + loaders.

Internal representation (see CONVENTIONS.md):
  Pattern -> {Panel} + [Stitch]
  Panel:   vertices (V,2) mm, edges (absolute control points), per-edge role / seam allowance,
           3D placement kept opaque, CCW loop.
  Stitch:  (panel, edge) x 2, flip, declared/derived intent type.

Loaders:
  load_garmentcode(spec_json_path_or_dict)  -- GarmentCode / GarmentCodeData / K&L-2021 "specification" JSON
  Pattern.from_json / to_json                -- our own GSL-M-lite JSON (mm, absolute control points)
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union, Any

import numpy as np

from .geometry import Edge, Line, QuadBezier, CubicBezier, Arc, signed_area, rot90

ROLES = ("seam", "hem", "opening", "fold", "dart_leg", "unknown")
STITCH_TYPES = ("plain", "ease", "gather", "unknown")

# default seam allowance by role, mm (industry defaults; configurable, NOT ground truth)
DEFAULT_SA_MM = {"seam": 10.0, "hem": 30.0, "opening": 6.0, "fold": 0.0, "dart_leg": 0.0, "unknown": 10.0}

# unit plausibility (CONVENTIONS §1, D-018, D-019). Extent = max bbox side of a panel, mm.
# Per panel: [MIN_EXTENT_MM, MAX_EXTENT_MM]; 5000 because gathered tiers reach 3,164 mm (rand_BC8PYBM7KO).
# Per garment: median panel extent in [MIN_MEDIAN_EXTENT_MM, MAX_MEDIAN_EXTENT_MM]. This is a sanity bound for gross
# corruption, NOT a unit detector: real garment medians span 74-1716 mm (a factor of 23), so a x10 / /10 garment can
# land inside any bound that admits the real data (D-019).
# Per batch (one input directory, i.e. one `units_in_meter` source): the median over garments of the per-garment
# median must lie in [BATCH_MEDIAN_MIN_MM, BATCH_MEDIAN_MAX_MM]; x10 lands >= 2000, /10 <= 100, x25.4 >= 5000.
# Garments outside the D-018 band [EXTENT_TAIL_MIN_MM, EXTENT_TAIL_MAX_MM] are kept and flagged `extent_tail`.
MIN_EXTENT_MM = 20.0
MAX_EXTENT_MM = 5000.0
MIN_MEDIAN_EXTENT_MM = 40.0
MAX_MEDIAN_EXTENT_MM = 3000.0
BATCH_MEDIAN_MIN_MM = 200.0
BATCH_MEDIAN_MAX_MM = 1000.0
EXTENT_TAIL_MIN_MM = 100.0
EXTENT_TAIL_MAX_MM = 1500.0


class UnitError(ValueError):
    pass


class FormatError(ValueError):
    pass


def median_extent(panels: Dict[str, "Panel"]) -> float:
    """Median panel extent (max bbox side, mm) of a garment; nan without panels."""
    if not panels:
        return float("nan")
    return float(np.median([max(p.bbox()) for p in panels.values()]))


def is_extent_tail(median_mm: float) -> bool:
    """D-019 point 3: garment median outside the D-018 band (kept, flagged for reporting)."""
    return bool(np.isfinite(median_mm)) and not (EXTENT_TAIL_MIN_MM <= median_mm <= EXTENT_TAIL_MAX_MM)


def check_median_extent(panels: Dict[str, "Panel"], context: str = "") -> float:
    """Garment-level sanity bound (D-018, widened by D-019): median panel extent (max bbox side, mm) must lie in
    [MIN_MEDIAN_EXTENT_MM, MAX_MEDIAN_EXTENT_MM], else UnitError. Catches gross corruption only; unit mistakes are
    detected per batch (`check_batch_median_extent`). Returns the median."""
    med = median_extent(panels)
    if np.isfinite(med) and (med < MIN_MEDIAN_EXTENT_MM or med > MAX_MEDIAN_EXTENT_MM):
        raise UnitError(f"{context + ': ' if context else ''}median panel extent {med:.1f} mm outside "
                        f"[{MIN_MEDIAN_EXTENT_MM}, {MAX_MEDIAN_EXTENT_MM}] mm (corrupt geometry?)")
    return med


def batch_median_extent(garment_medians: Sequence[float]) -> Dict[str, Any]:
    """D-019 point 2: median over garments of the per-garment median extent, with the batch bounds and a status
    ('ok' | 'fail' | 'empty')."""
    v = [float(m) for m in garment_medians if m is not None and np.isfinite(float(m))]
    med = float(np.median(v)) if v else float("nan")
    ok = bool(v) and BATCH_MEDIAN_MIN_MM <= med <= BATCH_MEDIAN_MAX_MM
    return {"median_of_medians_mm": round(med, 2) if v else med, "n_garments": len(v),
            "bounds_mm": [BATCH_MEDIAN_MIN_MM, BATCH_MEDIAN_MAX_MM], "status": "ok" if ok else ("fail" if v else "empty")}


def check_batch_median_extent(garment_medians: Sequence[float], context: str = "") -> Dict[str, Any]:
    """Batch-level unit check (D-019): UnitError when the median of per-garment median extents of one input directory
    lies outside [BATCH_MEDIAN_MIN_MM, BATCH_MEDIAN_MAX_MM] (x10 >= 2000 mm, /10 <= 100 mm, x25.4 >= 5000 mm)."""
    res = batch_median_extent(garment_medians)
    if res["status"] == "fail":
        raise UnitError(f"{context + ': ' if context else ''}median of garment median extents "
                        f"{res['median_of_medians_mm']:.1f} mm over {res['n_garments']} garments outside "
                        f"[{BATCH_MEDIAN_MIN_MM}, {BATCH_MEDIAN_MAX_MM}] mm (batch unit mistake, e.g. x10 or x25.4?)")
    return res


@dataclass
class Stitch:
    a: Tuple[str, int]
    b: Tuple[str, int]
    flip: bool = True
    type: str = "unknown"            # plain | ease | gather | unknown
    intent_source: str = "none"      # program | declared | heuristic | none
    flip_source: str = "default"     # placement | declared | default
    meta: Dict[str, Any] = field(default_factory=dict)

    def other(self, side: Tuple[str, int]) -> Tuple[str, int]:
        return self.b if tuple(side) == tuple(self.a) else self.a


@dataclass
class Panel:
    name: str
    vertices: np.ndarray                       # (V,2) mm
    endpoints: List[Tuple[int, int]]           # per edge (start_vertex, end_vertex)
    edges: List[Edge]                          # absolute geometry, synced with vertices
    placement: Dict[str, Any] = field(default_factory=dict)   # {'translation':[x,y,z],'rotation':[rx,ry,rz]}
    roles: List[str] = field(default_factory=list)
    sa_mm: List[Optional[float]] = field(default_factory=list)
    label: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=float)
        n = len(self.edges)
        if not self.roles:
            self.roles = ["unknown"] * n
        if not self.sa_mm:
            self.sa_mm = [None] * n

    def n_edges(self) -> int:
        return len(self.edges)

    def sync_edges(self):
        """Rewrite each edge's start/end from `vertices` (control points untouched)."""
        for e, (i, j) in zip(self.edges, self.endpoints):
            e.pts[0] = self.vertices[i].copy()
            e.pts[-1] = self.vertices[j].copy()

    def outline(self, tol: float = 0.1) -> np.ndarray:
        """Closed polygon (N,2) of the flattened sew line, without repeating the first point."""
        parts = []
        for e in self.edges:
            poly = e.flatten(tol)
            parts.append(poly[:-1])
        return np.vstack(parts)

    def area(self) -> float:
        return signed_area(self.outline(0.5))

    def bbox(self) -> Tuple[float, float]:
        o = self.outline(1.0)
        ext = o.max(axis=0) - o.min(axis=0)
        return float(ext[0]), float(ext[1])

    def is_loop(self) -> bool:
        n = len(self.endpoints)
        return all(self.endpoints[i][1] == self.endpoints[(i + 1) % n][0] for i in range(n))

    def sa(self, i: int) -> float:
        v = self.sa_mm[i]
        return float(v) if v is not None else DEFAULT_SA_MM.get(self.roles[i], 10.0)

    def reverse(self) -> Dict[int, int]:
        """Reverse loop orientation in place. Returns old_edge_index -> new_edge_index map."""
        n = len(self.edges)
        new_edges = [self.edges[n - 1 - k].reversed() for k in range(n)]
        new_eps = [(self.endpoints[n - 1 - k][1], self.endpoints[n - 1 - k][0]) for k in range(n)]
        self.edges = new_edges
        self.endpoints = new_eps
        self.roles = [self.roles[n - 1 - k] for k in range(n)]
        self.sa_mm = [self.sa_mm[n - 1 - k] for k in range(n)]
        self.meta["reversed"] = True
        return {old: n - 1 - old for old in range(n)}

    def copy(self) -> "Panel":
        return Panel(self.name, self.vertices.copy(), list(self.endpoints), [e.copy() for e in self.edges],
                     json.loads(json.dumps(self.placement)), list(self.roles), list(self.sa_mm), self.label,
                     json.loads(json.dumps(self.meta)))


@dataclass
class Pattern:
    name: str
    panels: Dict[str, Panel]
    stitches: List[Stitch]
    units: str = "mm"
    meta: Dict[str, Any] = field(default_factory=dict)   # design params, source file, lineage, intent info

    # ------------------------------------------------------------------
    def edge(self, ref: Tuple[str, int]) -> Edge:
        return self.panels[ref[0]].edges[ref[1]]

    def stitched_edges(self) -> Dict[Tuple[str, int], List[int]]:
        out: Dict[Tuple[str, int], List[int]] = {}
        for k, s in enumerate(self.stitches):
            out.setdefault(tuple(s.a), []).append(k)
            out.setdefault(tuple(s.b), []).append(k)
        return out

    def copy(self) -> "Pattern":
        return Pattern(self.name, {k: p.copy() for k, p in self.panels.items()},
                       [Stitch(tuple(s.a), tuple(s.b), s.flip, s.type, s.intent_source, s.flip_source, dict(s.meta))
                        for s in self.stitches], self.units, json.loads(json.dumps(self.meta, default=str)))

    # ---------------------------- our JSON -----------------------------
    def to_json(self, *, precision: Optional[int] = 4) -> Dict[str, Any]:
        """Export geometry; precision=None preserves full float coordinates for checkpoints."""
        if precision is not None and (isinstance(precision, bool) or not isinstance(precision, int) or not 0 <= precision <= 15):
            raise ValueError("precision must be None or an integer from 0 to 15")
        def coordinates(value):
            return (np.asarray(value) if precision is None else np.round(value, precision)).tolist()
        panels = {}
        for name, p in self.panels.items():
            edges = []
            for e, ep, role, sa in zip(p.edges, p.endpoints, p.roles, p.sa_mm):
                d: Dict[str, Any] = {"type": e.kind, "endpoints": list(ep), "role": role}
                if sa is not None:
                    d["sa_mm"] = sa
                if e.kind in ("quadratic", "cubic"):
                    d["ctrl"] = [coordinates(c) for c in e.pts[1:-1]]
                if e.kind == "arc":
                    d["radius"] = e.radius
                    d["large_arc"] = e.large_arc
                    d["center_side"] = e.center_side
                edges.append(d)
            panels[name] = {"vertices": coordinates(p.vertices), "edges": edges,
                            "placement": p.placement, "label": p.label, "meta": p.meta}
        return {"format": "gslm-lite", "version": 1, "units": "mm", "name": self.name,
                "panels": panels,
                "stitches": [{"a": list(s.a), "b": list(s.b), "flip": s.flip, "type": s.type,
                              "intent_source": s.intent_source, "flip_source": s.flip_source, "meta": s.meta}
                             for s in self.stitches],
                "meta": self.meta}

    def save(self, path: Union[str, Path], *, precision: Optional[int] = 4):
        Path(path).write_text(json.dumps(self.to_json(precision=precision), indent=1, default=str))

    @staticmethod
    def from_json(d: Dict[str, Any]) -> "Pattern":
        if d.get("format") != "gslm-lite":
            raise FormatError("not a gslm-lite file")
        panels = {}
        for name, pj in d["panels"].items():
            V = np.asarray(pj["vertices"], dtype=float)
            edges, eps, roles, sas = [], [], [], []
            for ej in pj["edges"]:
                i, j = ej["endpoints"]
                s, e = V[i], V[j]
                t = ej["type"]
                if t == "line":
                    edge = Line(s, e)
                elif t == "quadratic":
                    edge = QuadBezier(s, np.asarray(ej["ctrl"][0]), e)
                elif t == "cubic":
                    edge = CubicBezier(s, np.asarray(ej["ctrl"][0]), np.asarray(ej["ctrl"][1]), e)
                elif t == "arc":
                    edge = Arc(s, e, ej["radius"], ej.get("large_arc", False), ej.get("center_side", "right"))
                else:
                    raise FormatError(f"unknown edge type {t}")
                edges.append(edge)
                eps.append((int(i), int(j)))
                roles.append(ej.get("role", "unknown"))
                sas.append(ej.get("sa_mm"))
            panels[name] = Panel(name, V, eps, edges, pj.get("placement", {}), roles, sas, pj.get("label", ""), pj.get("meta", {}))
        stitches = [Stitch(tuple(s["a"]), tuple(s["b"]), bool(s.get("flip", True)), s.get("type", "unknown"),
                           s.get("intent_source", "none"), s.get("flip_source", "default"), s.get("meta", {}))
                    for s in d["stitches"]]
        return Pattern(d.get("name", ""), panels, stitches, "mm", d.get("meta", {}))

    @staticmethod
    def load(path: Union[str, Path]) -> "Pattern":
        return Pattern.from_json(json.loads(Path(path).read_text()))


# ----------------------------------------------------------------------------------------------
# GarmentCode / GarmentCodeData / K&L-2021 specification loader
# ----------------------------------------------------------------------------------------------
def _rel_to_abs(start: np.ndarray, end: np.ndarray, rel) -> np.ndarray:
    """K&L-2021 / pygarment relative control coordinates -> absolute.
    abs = S + cx*(E-S) + cy*rot90(E-S)   (rot90 = CCW perpendicular, length |E-S|)."""
    d = end - start
    return start + float(rel[0]) * d + float(rel[1]) * rot90(d)


def _arc_from_gc(start: np.ndarray, end: np.ndarray, params, scale: float) -> Arc:
    """pygarment CircleEdge serialisation -> Arc.

    `params` = [radius, large_arc, right] as written by pygarment 2.0.2 `CircleEdge.assembly` /
    `as_radius_flag` (GarmentCode d449629, the generator of GCD v2):
    * radius is ABSOLUTE in file units (`_rel_radius() * _straight_len()`), so radius_mm = r * scale;
    * `right` = `control_y < 0`: the arc's chord-midpoint lies to the RIGHT of travel S->E
      (`CircleEdgeFactory.from_points_radius` puts the control point at -(r -/+ c)/L when right).
      For a minor arc the centre is on the opposite side of that bulge, for a major arc on the same side.
    Verified edge by edge (length and midpoint) against pygarment's own edge objects with
    scripts/verify_loader.py on 200 GCD v2 garments (docs/data_audit.md). The earlier relative/absolute
    heuristic and the right == centre-side reading were both wrong (CORE_CHANGE_REQUESTS CR-001)."""
    r, large_arc, right = float(params[0]), bool(params[1]), bool(params[2])
    bulge = "right" if right else "left"
    centre = bulge if large_arc else ("left" if right else "right")
    arc = Arc(start, end, r * scale, large_arc=large_arc, center_side=centre)
    arc.meta_src = "absolute"  # type: ignore[attr-defined]
    return arc


def _euler_xyz_matrix(rot_deg) -> np.ndarray:
    rx, ry, rz = [math.radians(a) for a in rot_deg]
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx  # pygarment uses scipy Rotation.from_euler('XYZ') == Rz*Ry*Rx for extrinsic xyz


def panel_point_3d(panel: Panel, p2d: np.ndarray) -> Optional[np.ndarray]:
    pl = panel.placement or {}
    if "translation" not in pl:
        return None
    R = _euler_xyz_matrix(pl.get("rotation", [0, 0, 0]))
    t = np.asarray(pl["translation"], dtype=float)
    return R @ np.array([p2d[0], p2d[1], 0.0]) + t


def load_garmentcode(src: Union[str, Path, Dict[str, Any]], name: Optional[str] = None,
                     derive_flip: bool = True) -> Pattern:
    """Load a GarmentCode / GarmentCodeData `*_specification.json` (or K&L-2021 spec) into a Pattern.

    Handles: cm->mm scaling via properties.units_in_meter, relative curvature coordinates,
    quadratic/cubic/circle edges, CW->CCW normalisation (with stitch index remap), flip derivation
    from 3D placement.
    """
    if isinstance(src, (str, Path)):
        d = json.loads(Path(src).read_text())
        name = name or Path(src).stem.replace("_specification", "")
    else:
        d = src
        name = name or d.get("name", "pattern")
    pat = d["pattern"] if "pattern" in d else d
    props = d.get("properties", pat.get("properties", {})) or {}
    units_in_meter = float(props.get("units_in_meter", 100))  # GarmentCode: cm
    scale = 1000.0 / units_in_meter  # -> mm
    rel = props.get("curvature_coords", "relative") == "relative"

    panels: Dict[str, Panel] = {}
    remaps: Dict[str, Dict[int, int]] = {}
    for pname, pj in pat["panels"].items():
        V = np.asarray(pj["vertices"], dtype=float) * scale
        if V.ndim != 2 or V.shape[0] < 3:
            raise FormatError(f"panel {pname}: fewer than 3 vertices")
        edges: List[Edge] = []
        eps: List[Tuple[int, int]] = []
        for ej in pj["edges"]:
            i, j = int(ej["endpoints"][0]), int(ej["endpoints"][1])
            s, e = V[i], V[j]
            curv = ej.get("curvature")
            if curv is None:
                edge: Edge = Line(s, e)
            elif isinstance(curv, (list, tuple)):  # K&L-2021: bare [cx, cy] quadratic
                c = _rel_to_abs(s, e, curv) if rel else np.asarray(curv, dtype=float) * scale
                edge = QuadBezier(s, c, e)
            else:
                t = curv.get("type", "quadratic")
                params = curv.get("params", [])
                if t == "quadratic":
                    c = _rel_to_abs(s, e, params[0]) if rel else np.asarray(params[0], dtype=float) * scale
                    edge = QuadBezier(s, c, e)
                elif t == "cubic":
                    if rel:
                        c1, c2 = _rel_to_abs(s, e, params[0]), _rel_to_abs(s, e, params[1])
                    else:
                        c1, c2 = np.asarray(params[0]) * scale, np.asarray(params[1]) * scale
                    edge = CubicBezier(s, c1, c2, e)
                elif t == "circle":
                    edge = _arc_from_gc(s, e, params, scale)
                else:
                    raise FormatError(f"panel {pname}: unknown curvature type {t}")
            edges.append(edge)
            eps.append((i, j))
        placement = {}
        if "translation" in pj:
            placement = {"translation": [float(x) * scale for x in pj["translation"]],
                         "rotation": [float(x) for x in pj.get("rotation", [0, 0, 0])]}
        panel = Panel(pname, V, eps, edges, placement, label=str(pj.get("label", "")))
        ext = panel.bbox()
        if max(ext) < MIN_EXTENT_MM or max(ext) > MAX_EXTENT_MM:
            raise UnitError(f"panel {pname}: extent {ext} mm outside [{MIN_EXTENT_MM}, {MAX_EXTENT_MM}] mm, "
                            f"looks wrong (units_in_meter={units_in_meter})")
        if not panel.is_loop():
            panel.meta["not_a_loop"] = True
        if panel.area() < 0:
            remaps[pname] = panel.reverse()
        panels[pname] = panel
    check_median_extent(panels, f"{name} (units_in_meter={units_in_meter})")

    stitches: List[Stitch] = []
    for sj in pat.get("stitches", []):
        if len(sj) != 2:
            continue
        sides = []
        for side in sj:
            pn, ei = side["panel"], int(side["edge"])
            if pn in remaps:
                ei = remaps[pn][ei]
            sides.append((pn, ei))
        st = Stitch(sides[0], sides[1], flip=True, flip_source="default")
        # both panels reversed or none -> relative orientation unchanged; exactly one reversed -> toggle
        if (sides[0][0] in remaps) != (sides[1][0] in remaps):
            st.meta["reversed_one_side"] = True
        stitches.append(st)

    pattern = Pattern(name, panels, stitches, "mm",
                      {"source": "garmentcode", "units_in_meter": units_in_meter,
                       "design": d.get("parameters", {}), "properties": props})
    if derive_flip:
        derive_flips_from_placement(pattern)
    return pattern


def derive_flips_from_placement(pattern: Pattern) -> int:
    """Set stitch.flip from 3D endpoint proximity when both panels carry a placement. Returns #set."""
    n = 0
    for s in pattern.stitches:
        try:
            pa, pb = pattern.panels[s.a[0]], pattern.panels[s.b[0]]
            ea, eb = pa.edges[s.a[1]], pb.edges[s.b[1]]
        except (KeyError, IndexError):
            continue
        A0, A1 = panel_point_3d(pa, ea.start), panel_point_3d(pa, ea.end)
        B0, B1 = panel_point_3d(pb, eb.start), panel_point_3d(pb, eb.end)
        if A0 is None or B0 is None:
            continue
        same = np.linalg.norm(A0 - B0) + np.linalg.norm(A1 - B1)
        flipped = np.linalg.norm(A0 - B1) + np.linalg.norm(A1 - B0)
        s.flip = bool(flipped < same)
        s.flip_source = "placement"
        s.meta["flip_margin_mm"] = float(abs(same - flipped))
        n += 1
    return n
