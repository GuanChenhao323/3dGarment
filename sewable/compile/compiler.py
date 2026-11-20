"""Compiler: Pattern + ConstraintGraph + CompileProfile -> production geometry (CompiledPattern).

Per piece:
  sewline    flatten every edge to 0.1 mm chord error, decimate to >= 3 mm spacing, keep edge boundaries
             as turn points                                                  provenance: derived
  cutline    allowance to the right of travel (outside of the CCW loop) by edge role, corner rule per role
             pair (mitre with limit, intersect, mirrored hem fold), self-intersection loops removed
                                                                             widths: configured
  notches    from the graph's seam relations at corresponding arc-length fractions (equal arc length for
             seam_equal, proportional for ease / gather); each pair is added to the returned graph copy as a
             `notch_pair` constraint with provenance 'derived'
  grain      from the `grain` constraint, else profile.default_grain_dir (provenance 'configured')
  fold       from `fold` constraints (layer 6); mirror halves merged on fold only when enabled and the mirror
             Procrustes residual is below profile.merge_residual_mm
  text       ASTM piece system text, every value with provenance
Nothing here infers sewing intent from geometry.
"""
from __future__ import annotations

import datetime as _dt
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ..core.constraints import Constraint, ConstraintError, ConstraintGraph, seam_relations_from_stitches
from ..core.geometry import decimate_min_spacing, douglas_peucker, rot90, unit, cross2
from ..core.pattern import Pattern, Panel
from . import geom
from .profile import CompileProfile

COMPILE_VERSION = "1.0.0"

TAG_PLAIN, TAG_TURN, TAG_CURVE = 0, 1, 2


# ------------------------------------------------------------------------------------------------
# data classes
# ------------------------------------------------------------------------------------------------
@dataclass
class Field:
    """A compiled value with its provenance (CONVENTIONS.md §8.2) and where it came from."""
    value: Any
    provenance: str
    source: str = ""

    def to_json(self) -> Dict[str, Any]:
        v = self.value
        if isinstance(v, np.ndarray):
            v = np.round(v, 4).tolist()
        return {"value": v, "provenance": self.provenance, "source": self.source}


@dataclass
class Notch:
    xy: np.ndarray            # on the cut line (block frame, mm)
    sew_xy: np.ndarray        # corresponding point on the sew line
    kind: str                 # slit | V
    depth: float
    width: float
    angle: float              # degrees, direction from the cut line into the piece
    layer: int
    edge: int
    frac: float               # arc-length fraction along the edge in its own direction
    pair_id: str              # id of the notch_pair constraint
    relation: str             # id of the seam relation it was derived from
    provenance: str = "derived"

    def as_tuple(self) -> Tuple[Tuple[float, float], str, float, float, float]:
        return (float(self.xy[0]), float(self.xy[1])), self.kind, self.depth, self.width, self.angle


@dataclass
class CompiledPiece:
    name: str                                  # DXF block / Piece Name (<= 20 chars, unique)
    panel: str
    sewline: Field                             # (N,2) closed, first point not repeated
    sew_edge_start: List[int]                  # index into sewline of each edge's start (turn points)
    cutline: Field                             # (M,2) closed
    cut_tags: np.ndarray                       # per cut vertex: 0 plain, 1 turn, 2 curve
    allowance: List[Field]                     # per edge, mm
    roles: List[Field]                         # per edge, fine role used for the allowance lookup
    notches: List[Notch]
    grain: Field                               # (2,2) start/end
    fold: Optional[Field] = None               # (2,2) layer-6 mirror/fold line
    drills: List[Field] = field(default_factory=list)
    text: Dict[str, Field] = field(default_factory=dict)
    annotations: List[Field] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def turn_points(self) -> np.ndarray:
        return self.cutline.value[self.cut_tags == TAG_TURN]

    @property
    def curve_points(self) -> np.ndarray:
        return self.cutline.value[self.cut_tags == TAG_CURVE]

    def sew_turn_points(self) -> np.ndarray:
        return self.sewline.value[self.sew_edge_start]

    def to_json(self) -> Dict[str, Any]:
        return {"name": self.name, "panel": self.panel, "sewline": self.sewline.to_json(),
                "cutline": self.cutline.to_json(), "allowance": [a.to_json() for a in self.allowance],
                "roles": [r.to_json() for r in self.roles],
                "notches": [{"xy": np.round(n.xy, 3).tolist(), "kind": n.kind, "depth": n.depth, "width": n.width,
                             "angle": round(n.angle, 3), "edge": n.edge, "frac": round(n.frac, 6), "pair": n.pair_id,
                             "relation": n.relation, "provenance": n.provenance} for n in self.notches],
                "grain": self.grain.to_json(), "fold": self.fold.to_json() if self.fold else None,
                "drills": [d.to_json() for d in self.drills], "text": {k: v.to_json() for k, v in self.text.items()},
                "meta": self.meta}


@dataclass
class CompiledPattern:
    name: str
    pieces: Dict[str, CompiledPiece]           # keyed by panel name
    graph: ConstraintGraph                     # copy of the input graph + derived notch_pair constraints
    profile: CompileProfile
    style: Dict[str, Field]
    version: str = COMPILE_VERSION
    merged: Dict[str, str] = field(default_factory=dict)     # panel_b -> panel_a (merged on fold)
    warnings: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    def by_block(self) -> Dict[str, CompiledPiece]:
        return {p.name: p for p in self.pieces.values()}

    def to_json(self) -> Dict[str, Any]:
        return {"format": "compiled-pattern", "compile_version": self.version, "name": self.name,
                "style": {k: v.to_json() for k, v in self.style.items()},
                "pieces": {k: p.to_json() for k, p in self.pieces.items()}, "merged": self.merged,
                "warnings": self.warnings, "meta": self.meta, "profile": self.profile.to_dict()}


# ------------------------------------------------------------------------------------------------
# roles and allowance
# ------------------------------------------------------------------------------------------------
def edge_role(panel: Panel, i: int, profile: CompileProfile) -> Tuple[str, str, str]:
    """(fine role, provenance, source) for edge i."""
    key = f"{panel.name}:{i}"
    if key in profile.role_overrides:
        return profile.role_overrides[key], "configured", f"role_overrides[{key}]"
    er = panel.meta.get("edge_roles")
    if isinstance(er, dict):
        er = {int(k): v for k, v in er.items()}
        if i in er and er[i]:
            return str(er[i]), panel.meta.get("edge_roles_provenance", "unknown"), "panel.meta.edge_roles"
    elif isinstance(er, (list, tuple)) and i < len(er) and er[i]:
        return str(er[i]), panel.meta.get("edge_roles_provenance", "unknown"), "panel.meta.edge_roles"
    return panel.roles[i], panel.meta.get("roles_provenance", "unknown"), "panel.roles"


def _allowances(pattern: Pattern, panel: Panel, graph: ConstraintGraph, profile: CompileProfile,
                fold_edges: Dict[int, Constraint]) -> Tuple[List[Field], List[Field]]:
    allow, roles = [], []
    for i in range(panel.n_edges()):
        role, rprov, rsrc = edge_role(panel, i, profile)
        if i in fold_edges:
            c = fold_edges[i]
            roles.append(Field("fold", c.provenance, f"graph:{c.id}"))
            allow.append(Field(0.0, c.provenance, f"graph:{c.id} (fold edge, no allowance)"))
            continue
        roles.append(Field(role, rprov, rsrc))
        sa = panel.sa_mm[i] if i < len(panel.sa_mm) else None
        if profile.use_pattern_sa and sa is not None:
            allow.append(Field(float(sa), pattern.meta.get("provenance", "unknown"), "panel.sa_mm"))
        else:
            allow.append(Field(profile.allowance_for(role), "configured", f"profile.allowance_mm[{role}]"))
    return allow, roles


# ------------------------------------------------------------------------------------------------
# sew line
# ------------------------------------------------------------------------------------------------
def flatten_edges(panel: Panel, profile: CompileProfile) -> List[np.ndarray]:
    out = []
    for ei, e in enumerate(panel.edges):
        if profile.quality_mode != "legacy":
            from .quality import edge_polyline, QualityConflict
            try:
                out.append(edge_polyline(e, profile))
            except QualityConflict as exc:
                raise QualityConflict(exc.code, panel=panel.name, edge=ei, **exc.details) from exc
            continue
        poly = douglas_peucker(e.flatten(profile.chord_tol_mm), profile.chord_tol_mm)
        out.append(decimate_min_spacing(poly, profile.cutter_spacing_mm))
    return out


def _sewline(per_edge: List[np.ndarray]) -> Tuple[np.ndarray, List[int]]:
    parts, starts, acc = [], [], 0
    for poly in per_edge:
        starts.append(acc)
        parts.append(poly[:-1])
        acc += len(poly) - 1
    return np.vstack(parts), starts


# ------------------------------------------------------------------------------------------------
# cut line (offset with corner rules)
# ------------------------------------------------------------------------------------------------
def _offset_edge(poly: np.ndarray, w: float, profile: CompileProfile):
    """Offset an open edge polyline to the right by w. Returns (first line (p, d), last line (p, d), interior
    points list with tags)."""
    segs = []
    for k in range(len(poly) - 1):
        d = unit(poly[k + 1] - poly[k])
        if not np.any(d):
            continue
        n = -rot90(d)
        segs.append((poly[k] + w * n, poly[k + 1] + w * n, d, poly[k], poly[k + 1]))
    if not segs:  # zero-length edge
        p = poly[0]
        return (p, np.array([1.0, 0.0])), (p, np.array([1.0, 0.0])), []
    interior = []
    for k in range(1, len(segs)):
        a1, b1, d1, _, V = segs[k - 1]
        a2, b2, d2, _, _ = segs[k]
        if w == 0.0:
            interior.append((V.copy(), TAG_CURVE))
            continue
        pts = _join(V, b1, d1, a2, d2, w, w, "mitre", profile)
        interior += [(p, TAG_CURVE) for p in pts]
    first = (segs[0][0], segs[0][2])
    last = (segs[-1][1], segs[-1][2])
    return first, last, interior


def _clip_mitre(V, X, b1, d1, a2, d2, c):
    u = unit(X - V)
    out = []
    for (p, d) in ((b1, d1), (a2, d2)):
        du = float(np.dot(d, u))
        if abs(du) < 1e-9:
            out.append(p.copy())
        else:
            s = (c - float(np.dot(p - V, u))) / du
            out.append(p + s * d)
    return out


def _join(V, b1, d1, a2, d2, w1, w2, rule, profile: CompileProfile, hem_in: Optional[bool] = None):
    """Corner points joining the offset line (b1, d1) of the incoming edge to (a2, d2) of the outgoing one."""
    wmax = max(w1, w2)
    if wmax <= 0.0:
        return [V.copy()]
    if rule == "square":
        return [b1.copy(), a2.copy()] if np.linalg.norm(b1 - a2) > 1e-6 else [b1.copy()]
    if rule == "mirror_fold" and hem_in is not None:
        pts = _mirror_fold(V, b1, d1, a2, d2, w1, w2, hem_in, profile)
        if pts is not None:
            return pts
        rule = "mitre"
    X = geom.line_intersection(b1, d1, a2, d2)
    if X is None:
        return [b1.copy(), a2.copy()] if np.linalg.norm(b1 - a2) > 1e-6 else [b1.copy()]
    dist = float(np.linalg.norm(X - V))
    turn = cross2(d1, d2)
    limit = profile.miter_limit if rule == "mitre" else profile.intersect_cap
    if turn > 0 and dist > limit * wmax:
        return _clip_mitre(V, X, b1, d1, a2, d2, limit * wmax)
    if turn <= 0 and dist > profile.intersect_cap * wmax:  # nearly reversing concave corner
        return [b1.copy(), a2.copy()]
    return [X]


def _mirror_fold(V, b1, d1, a2, d2, w1, w2, hem_in: bool, profile: CompileProfile):
    """Hem corner: the other edge's allowance line is mirrored about the hem fold line (the hem sew line)
    so that the turned-up hem matches the garment. Returns [P, Q] / [Q, P] or None when degenerate."""
    if hem_in:   # hem then other: fold line along the incoming direction
        F_dir, S_p, S_d, H_p, H_d, w_s = d1, a2, d2, b1, d1, w2
    else:
        F_dir, S_p, S_d, H_p, H_d, w_s = d2, b1, d1, a2, d2, w1
    if w_s <= 0.0:
        return None
    P = geom.line_intersection(S_p, S_d, V, F_dir)
    if P is None:
        return None
    S_dm = geom.reflect_dir(S_d, F_dir)
    Q = geom.line_intersection(P, S_dm, H_p, H_d)
    if Q is None:
        return None
    wmax = max(w1, w2)
    if np.linalg.norm(P - V) > profile.intersect_cap * wmax or np.linalg.norm(Q - V) > profile.intersect_cap * wmax:
        return None
    return [Q, P] if hem_in else [P, Q]


def _cutline(per_edge: List[np.ndarray], widths: List[float], roles: List[str], profile: CompileProfile,
             curved: List[bool]):
    n = len(per_edge)
    offs = [_offset_edge(per_edge[i], widths[i], profile) for i in range(n)]
    pts: List[np.ndarray] = []
    tags: List[int] = []
    rules_used = []
    for i in range(n):
        j = (i - 1) % n  # incoming edge
        V = per_edge[i][0]
        b1, d1 = offs[j][1]
        a2, d2 = offs[i][0]
        rule = profile.corner_rule(roles[j], roles[i])
        hem_in = None
        if rule == "mirror_fold":
            if roles[j] == "hem" and roles[i] != "hem":
                hem_in = True
            elif roles[i] == "hem" and roles[j] != "hem":
                hem_in = False
            else:
                rule = profile.corner_default
        corner = _join(V, b1, d1, a2, d2, widths[j], widths[i], rule, profile, hem_in)
        rules_used.append(rule)
        for ci, p in enumerate(corner):
            pts.append(p)
            # Preserve one design-corner anchor; remaining join points are generated.
            tags.append(3 if profile.quality_mode == "strict" and ci == 0 else TAG_TURN)
        for p, t in offs[i][2]:
            pts.append(p)
            tags.append(t if curved[i] else TAG_PLAIN)
    poly = np.vstack(pts)
    tg = np.asarray(tags, int)
    poly, tg = geom.dedupe(poly, tg, 1e-6)
    poly, tg, removed = geom.remove_loops(poly, tg, new_tag=4 if profile.quality_mode == "strict" else TAG_TURN)
    poly, tg = geom.dedupe(poly, tg, 1e-6)
    if profile.quality_mode == "strict":
        from .quality import cut_polyline
        poly, tg = cut_polyline(poly, tg, profile)
    elif profile.quality_mode == "legacy":
        poly, tg = geom.decimate_closed(poly, tg, profile.cutter_spacing_mm, keep_tag=TAG_TURN)
    sources = [{1: "join", 2: "curve", 3: "design_corner", 4: "loop_intersection", 0: "plain"}[int(t)] for t in tg]
    tg = np.where(tg >= 3, TAG_TURN, tg)
    return poly, tg, removed, rules_used, sources


# ------------------------------------------------------------------------------------------------
# notches
# ------------------------------------------------------------------------------------------------
def notch_positions(L: float, profile: CompileProfile) -> List[float]:
    """Arc-length positions along a seam of length L measured from its start: first notch ~250 mm (at most
    0.4 L on short seams), spacing <= 600 mm, never symmetric about the seam midpoint."""
    if L < profile.notch_min_seam_mm:
        return []
    s1 = min(profile.notch_first_mm, profile.notch_first_frac_max * L)
    for _ in range(8):
        R = L - s1
        k = max(1, int(math.ceil(R / profile.notch_max_spacing_mm - 1e-9)))
        pos = [s1 + j * R / k for j in range(k)]
        if not is_symmetric(pos, L, profile.notch_sym_tol_mm):
            return pos
        s1 *= 0.8
    return pos


def is_symmetric(pos: List[float], L: float, tol: float) -> bool:
    if not pos:
        return False
    a = np.sort(np.asarray(pos))
    b = np.sort(L - np.asarray(pos))
    return bool(np.all(np.abs(a - b) <= tol))


def _snap_to_cut(sew_pt, tangent, w, cut):
    n = -rot90(tangent)
    cand = sew_pt + w * n
    if w <= 0.0:
        return sew_pt.copy(), math.degrees(math.atan2(-n[1], -n[0]))
    q, _, _ = geom.closest_point_on_polyline(cand, cut, True)
    v = sew_pt - q
    if np.linalg.norm(v) < 1e-9:
        v = -n
    return q, math.degrees(math.atan2(v[1], v[0]))


# ------------------------------------------------------------------------------------------------
# grain
# ------------------------------------------------------------------------------------------------
def grain_segment(sew: np.ndarray, direction, frac: float) -> np.ndarray:
    d = unit(np.asarray(direction, float))
    C = geom.centroid(sew)
    A, B = geom.segments(sew, True)
    ss = []
    for a, b in zip(A, B):
        X = geom.line_intersection(C, d, a, b - a)
        if X is None:
            continue
        ab = b - a
        t = float(np.dot(X - a, ab) / max(np.dot(ab, ab), 1e-12))
        if -1e-9 <= t <= 1 + 1e-9:
            ss.append(float(np.dot(X - C, d)))
    ss = sorted(ss)
    lo, hi = None, None
    for k in range(0, len(ss) - 1, 2):
        if ss[k] <= 0.0 <= ss[k + 1]:
            lo, hi = ss[k], ss[k + 1]
    if lo is None:
        if len(ss) >= 2:
            k = int(np.argmax([ss[i + 1] - ss[i] for i in range(0, len(ss) - 1, 2)])) * 2
            lo, hi = ss[k], ss[k + 1]
        else:
            proj = (sew - C) @ d
            lo, hi = float(proj.min()), float(proj.max())
    mid, half = 0.5 * (lo + hi), 0.5 * frac * (hi - lo)
    return np.vstack([C + (mid - half) * d, C + (mid + half) * d])


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------
def _block_names(names: List[str], maxlen: int) -> Dict[str, str]:
    out, used = {}, set()
    for n in names:
        base = re.sub(r"[^A-Za-z0-9_\-]", "_", n)[:maxlen] or "PIECE"
        cand, k = base, 1
        while cand in used:
            suffix = f"_{k}"
            cand = base[: maxlen - len(suffix)] + suffix
            k += 1
        used.add(cand)
        out[n] = cand
    return out


def _graph_copy(graph: ConstraintGraph) -> ConstraintGraph:
    return ConstraintGraph.from_json(graph.to_json())


def _default_graph(pattern: Pattern) -> ConstraintGraph:
    try:
        return seam_relations_from_stitches(pattern, provenance="derived")
    except ConstraintError as ex:
        raise ValueError(f"cannot derive seam relations from stitches ({ex}); pass a ConstraintGraph") from ex


def _find_stitch(pattern: Pattern, a, b):
    for k, s in enumerate(pattern.stitches):
        if {tuple(s.a), tuple(s.b)} == {tuple(a), tuple(b)}:
            return k, s
    return None, None


def _axis_edge(panel: Panel, axis: Dict, tol: float = 0.5) -> Optional[int]:
    p0 = np.asarray(axis["point"], float)
    u = unit(np.asarray(axis["dir"], float))
    for i, e in enumerate(panel.edges):
        if e.kind != "line":
            continue
        dist = [abs(cross2(u, np.asarray(q) - p0)) for q in (e.start, e.end)]
        if max(dist) <= tol:
            return i
    return None


# ------------------------------------------------------------------------------------------------
# main entry
# ------------------------------------------------------------------------------------------------
def compile_pattern(pattern: Pattern, graph: Optional[ConstraintGraph] = None,
                    profile: Optional[CompileProfile] = None) -> CompiledPattern:
    profile = profile or CompileProfile()
    profile.validate()
    warnings: List[str] = []
    if graph is None:
        graph = _default_graph(pattern)
        warnings.append("no constraint graph given: seam relations derived from stitches (provenance 'derived')")
    out_graph = _graph_copy(graph)
    for prob in out_graph.validate_against(pattern):
        warnings.append(f"graph: {prob}")

    # ---- symmetry: decide merges ------------------------------------------------------------------
    merged: Dict[str, str] = {}
    mirror_axis_edge: Dict[str, Tuple[int, Constraint]] = {}
    mirrors_meta = []
    for c in out_graph.by_type("mirror"):
        pa, pb = c.args["panel_a"], c.args["panel_b"]
        if pa not in pattern.panels or pb not in pattern.panels:
            continue
        res = geom.mirror_residual(pattern.panels[pa], pattern.panels[pb], c.args["axis"])
        entry = {"constraint": c.id, "panel_a": pa, "panel_b": pb, "residual_mm": res["max_mm"], "action": "explicit"}
        if profile.merge_mirrored and res["max_mm"] < profile.merge_residual_mm and pb not in merged and pa not in merged:
            ei = _axis_edge(pattern.panels[pa], c.args["axis"])
            if ei is not None:
                merged[pb] = pa
                mirror_axis_edge[pa] = (ei, c)
                entry["action"] = "merged_on_fold"
            else:
                entry["action"] = "explicit (axis does not lie on an edge of panel_a)"
        mirrors_meta.append(entry)

    # ---- fold edges ---------------------------------------------------------------------------------
    fold_edges: Dict[str, Dict[int, Constraint]] = {}
    for c in out_graph.by_type("fold"):
        fold_edges.setdefault(c.args["panel"], {})[int(c.args["edge"])] = c
    for pa, (ei, c) in mirror_axis_edge.items():
        fold_edges.setdefault(pa, {})[ei] = c

    # ---- per-panel geometry -------------------------------------------------------------------------
    names = [n for n in pattern.panels if n not in merged]
    blocks = _block_names(names, profile.max_piece_name)
    pieces: Dict[str, CompiledPiece] = {}
    per_edge_all: Dict[str, List[np.ndarray]] = {}
    for name in names:
        pan = pattern.panels[name]
        per_edge = flatten_edges(pan, profile)
        per_edge_all[name] = per_edge
        sew, starts = _sewline(per_edge)
        allow, roles = _allowances(pattern, pan, out_graph, profile, fold_edges.get(name, {}))
        widths = [a.value for a in allow]
        role_names = [r.value for r in roles]
        curved = [e.kind != "line" for e in pan.edges]
        try:
            cut, tags, removed, rules, cut_sources = _cutline(per_edge, widths, role_names, profile, curved)
        except ValueError as exc:
            from .quality import QualityConflict
            if isinstance(exc, QualityConflict):
                raise QualityConflict(exc.code, panel=name, **exc.details) from exc
            raise
        # grain
        gcs = [c for c in out_graph.by_type("grain") if c.args["panel"] == name]
        if gcs:
            gdir = np.asarray(gcs[0].args["dir"], float)
            gfield_prov, gsrc = gcs[0].provenance, f"graph:{gcs[0].id}"
        else:
            gdir = np.asarray(profile.default_grain_dir, float)
            gfield_prov, gsrc = "configured", "profile.default_grain_dir"
        grain = Field(grain_segment(sew, gdir, profile.grain_length_frac), gfield_prov, gsrc)
        # fold / mirror line
        fold = None
        if name in mirror_axis_edge:
            ei, c = mirror_axis_edge[name]
            e = pan.edges[ei]
            fold = Field(np.vstack([e.start, e.end]), "derived", f"graph:{c.id} (mirror merged on fold)")
        elif name in fold_edges and fold_edges[name]:
            ei, c = sorted(fold_edges[name].items())[0]
            e = pan.edges[ei]
            fold = Field(np.vstack([e.start, e.end]), c.provenance, f"graph:{c.id}")
        piece = CompiledPiece(blocks[name], name, Field(sew, "derived", f"flatten chord {profile.chord_tol_mm} mm, "
                                                        f"spacing target {profile.cutter_spacing_mm} mm; mode {profile.quality_mode}"),
                              starts, Field(cut, "derived", "offset of sewline by configured allowance"), tags,
                              allow, roles, [], grain, fold)
        piece.meta.update({"loops_removed": removed, "corner_rules": rules})
        if profile.quality_mode != "legacy":
            from .quality import budget, rounding_bound
            piece.meta.update(quality_mode=profile.quality_mode, curve_bound_mm=budget(profile),
                              output_rounding_bound_mm=rounding_bound(profile), cut_point_sources=cut_sources)
        pieces[name] = piece

    # ---- notches from seam relations ----------------------------------------------------------------
    n_pair = 0
    existing_ids = {c.id for c in out_graph.constraints}
    for c in list(out_graph.by_type("seam_equal", "ease", "gather")):
        A, B = tuple(c.args["a"]), tuple(c.args["b"])
        if A[0] not in pieces or B[0] not in pieces:
            continue  # merged away or unknown panel
        if A[0] in mirror_axis_edge and A[1] == mirror_axis_edge[A[0]][0]:
            continue
        if B[0] in mirror_axis_edge and B[1] == mirror_axis_edge[B[0]][0]:
            continue
        k, st = _find_stitch(pattern, A, B)
        if st is None:
            warnings.append(f"{c.id}: seam relation without a stitch, no notches derived")
            continue
        try:
            eA, eB = pattern.edge(A), pattern.edge(B)
        except (KeyError, IndexError):
            continue
        LA, LB = eA.length(), eB.length()
        ref_is_a = LA <= LB
        Lref, Loth = (LA, LB) if ref_is_a else (LB, LA)
        for idx, pos in enumerate(notch_positions(Lref, profile)):
            f_ref = pos / Lref
            if c.type == "seam_equal":
                f_oth_matched = min(pos / Loth, 1.0) if Loth > 0 else 0.0
            else:
                f_oth_matched = f_ref
            f_oth = 1.0 - f_oth_matched if st.flip else f_oth_matched
            fA, fB = (f_ref, f_oth) if ref_is_a else (f_oth, f_ref)
            while f"d:{n_pair}" in existing_ids:
                n_pair += 1
            pid = f"d:{n_pair}"
            existing_ids.add(pid)
            n_pair += 1
            out_graph.add(Constraint("notch_pair", {"a": A, "s": round(fA, 6), "b": B, "t": round(fB, 6)}, "derived",
                                     id=pid, meta={"relation": c.id, "stitch": k, "index": idx, "relation_type": c.type}))
            for (pn, ei), f in ((A, fA), (B, fB)):
                piece = pieces[pn]
                edge = pattern.panels[pn].edges[ei]
                P, tan = geom.edge_point_at_fraction(edge, f)
                w = piece.allowance[ei].value
                xy, ang = _snap_to_cut(P, tan, w, piece.cutline.value)
                piece.notches.append(Notch(xy, P, profile.notch_shape, profile.notch_depth_mm, profile.notch_width_mm,
                                           ang, profile.notch_layer, ei, f, pid, c.id))

    # ---- drills at dart apexes -------------------------------------------------------------------------
    for c in out_graph.by_type("dart"):
        pn, vi = c.args["apex"]
        if pn not in pieces:
            continue
        pan = pattern.panels[pn]
        apex = pan.vertices[int(vi)]
        legs = [pattern.edge(tuple(c.args[k])) for k in ("leg1", "leg2")]
        far = [lg.end if np.linalg.norm(lg.start - apex) < np.linalg.norm(lg.end - apex) else lg.start for lg in legs]
        u = unit(0.5 * (far[0] + far[1]) - apex)
        p = apex + profile.drill_setback_mm * u
        if not geom.point_in_polygon(p[None], pieces[pn].sewline.value)[0]:
            p = apex - profile.drill_setback_mm * u
        pieces[pn].drills.append(Field(p, "derived", f"graph:{c.id} apex, set-back {profile.drill_setback_mm} mm (configured)"))

    # ---- piece text ----------------------------------------------------------------------------------
    for name, piece in pieces.items():
        pan = pattern.panels[name]
        has_fold = piece.fold is not None
        mat = pan.meta.get("material")
        piece.text = {
            "Piece Name": Field(piece.name, "derived", f"panel name '{name}'"),
            "Quantity": Field("1", "configured", "explicit pieces, one per panel"),
            "Rotation": Field(profile.rotation_text(), "configured", f"profile.rotation_mode={profile.rotation_mode}"),
            "Flip": Field("N", "configured", "pieces exported face-up, mirror pairs explicit"),
            "Tilt": Field(profile.tilt, "configured", "profile.tilt"),
            "Fold": Field("Y" if has_fold else "N", "derived" if has_fold else "configured",
                          piece.fold.source if has_fold else "no fold/mirror constraint"),
            "Material": Field(str(mat), pattern.meta.get("provenance", "unknown"), "panel.meta.material") if mat
            else Field(profile.material, "configured", "profile.material"),
        }
        pl = pan.placement or {}
        if pl:
            vals = list(pl.get("translation", [])) + list(pl.get("rotation", []))
            piece.annotations.append(Field("placement: " + ",".join(f"{float(v):.3f}" for v in vals),
                                           "derived", "panel.placement (opaque, round trip)"))
        piece.annotations.append(Field(f"sewable compile_version: {COMPILE_VERSION}", "configured", "COMPILE_VERSION"))
        if name in mirror_axis_edge:
            pb = [b for b, a in merged.items() if a == name]
            piece.annotations.append(Field(f"merged mirror: {','.join(pb)}", "derived", "mirror constraint"))

    # ---- style text ----------------------------------------------------------------------------------
    if profile.creation_datetime:
        dt = _dt.datetime.strptime(profile.creation_datetime, "%Y-%m-%d %H:%M:%S")
        dprov = "configured"
    else:
        dt = _dt.datetime.now().replace(microsecond=0)
        dprov = "derived"
    style = {
        "Style Name": Field(profile.style_name or pattern.name, "configured", "profile.style_name"),
        "Creation Date": Field(dt.strftime("%m/%d/%Y"), dprov, "profile.creation_datetime or now"),
        "Creation Time": Field(dt.strftime("%H:%M:%S"), dprov, "profile.creation_datetime or now"),
        "Author": Field(profile.author, "configured", "profile.author"),
        "Sample Size": Field(profile.sample_size, "configured", "profile.sample_size"),
        "Grade Rule Table": Field(profile.grade_rule_table, "configured", "profile.grade_rule_table"),
        "Units": Field(profile.units, "configured", "profile.units"),
        "ASTM/D13 Proposal 1 Version": Field(profile.astm_version, "configured", "profile.astm_version"),
        "Curve Tolerance": Field(f"{profile.chord_tol_mm * profile.unit_scale:.{profile.decimals}f}", "configured",
                                 "profile.chord_tol_mm"),
    }
    meta = {"mirrors": mirrors_meta, "n_notch_pairs": len(out_graph.by_type("notch_pair")) - len(graph.by_type("notch_pair")),
            "pattern_meta_source": pattern.meta.get("source")}
    return CompiledPattern(pattern.name, pieces, out_graph, profile, style, COMPILE_VERSION, merged, warnings, meta)
