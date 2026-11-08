"""SGSL: the text form of a constrained-sketch pattern (PatternGSL-style JSON + constraint tokens).

One garment is one compact JSON object (no whitespace, fixed key order, see docs/gen.md):

    {"meta":{"units":"mm","n_panels":3,"n_stitches":5,"compact_mirror":0},
     "panels":[{"name":"back","verts":[[0,0],[250,0],...],"edges":[["line"],["quad",[-3,9]],...],
                "roles":["hem",...],"place":[0,0,-100,0,180,0]}, ...],
     "stitches":[[["back",1],["front",1],0], ...],
     "constraints":[["seam_equal",["back",1],["front",1]],["ease",["sleeve",3],["front",2],0.05], ...],
     "quantities":[["hem_width","edge_length",[["front",0]]], ...]}

Geometry
- Coordinates are mm, rounded to 1 mm (the solver owns precision, cf. NGL / GarmentGPT: VLMs regress numbers
  poorly). Panel loops are CCW and canonical: vertex k is the start of edge k, edge k runs k -> k+1.
- Straight edges carry no parameters (PatternGSL). Curve parameters are relative to the edge endpoints:
  quad = control point minus chord midpoint, cubic = (c1 - start, c2 - end), arc = [s] (vocabulary v2, D-042):
  the signed sagitta in mm at 0.1 mm, the distance from the chord midpoint to the arc midpoint, positive when the
  arc bulges to the right of travel S -> E; |s| > chord / 2 is the large arc. Length from s is well conditioned at
  every sweep, unlike the v1 item [radius, large_arc, "L"|"R"] (reports/arc_length.md); v1 is still decoded.
- Optional per panel: "roles" (edge roles, sewable.core.pattern.ROLES), "place" ([tx,ty,tz] mm + [rx,ry,rz] deg),
  "ep" (explicit endpoints, only for panels that are not a canonical closed loop).

Stitches are [edge_ref, edge_ref, flip] with edge_ref = [panel NAME, edge INDEX]. Stitch intent is not written
on the stitch: it is the seam relation (seam_equal | ease | gather) in the constraint list (CONVENTIONS §3, §8.3).

Constraints use exactly the ten types with positional arguments:
    ["seam_equal", A, B]                    ["ease", A, B, r_max]           ["gather", A, B, r]
    ["mirror", panel_a, panel_b, [px,py], [dx,dy]]                          ["dart", L1, L2, [panel, apex_vertex]]
    ["dimension", quantity, value_mm, soft(0|1)(, "expr")]                  ["tangent", panel, vertex]
    ["notch_pair", A, s, B, t]              ["grain", panel, [dx,dy]]       ["fold", panel, edge]

Compact mirror mode drops panel_b of every mirror constraint whose geometry is the reflection of panel_a and
references panel_b by the indices of the canonical reconstruction (`mirror_panel`).

`text_to_pattern` never raises: it repairs truncated/malformed JSON, skips invalid items and reports problems.
It rejects (problem string starting with "reject:") only when no panel or no stitch survives.
"""
from __future__ import annotations

import json
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..core.constraints import (ALL_TYPES, GATHER_MIN, Constraint, ConstraintError, ConstraintGraph, Quantity)
from ..core.geometry import Arc, CubicBezier, Edge, Line, QuadBezier, unit
from ..core.pattern import ROLES, Panel, Pattern, Stitch

FORMAT_VERSION = "sgsl-2"   # v2: arc item is the signed sagitta (D-042)
CONSTRAINT_TOKENS: Tuple[str, ...] = tuple(ALL_TYPES)       # exactly the ten types, canonical order
EDGE_TOKENS = ("line", "quad", "cubic", "arc")
SEAM_TYPES = ("seam_equal", "ease", "gather")
SEAM_TO_STITCH = {"seam_equal": "plain", "ease": "ease", "gather": "gather"}
QUANTITY_KINDS = ("edge_length", "vertex_distance", "panel_width", "panel_height", "seam_length")
NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")

# number precision in the text (decimals); coordinates are integers in mm
RATIO_DECIMALS = 3          # ease r_max, gather r
FRACTION_DECIMALS = 3       # notch arc-length fractions
SAGITTA_DECIMALS = 1        # arc sagitta (mm), D-042
DIR_DECIMALS = 3            # unit vectors (grain, mirror axis)
VALUE_DECIMALS = 0          # dimension values (mm)



# =============================================================================================
# small helpers
# =============================================================================================
class _Raw(str):
    """A pre-formatted number emitted verbatim."""


def _fmt(x: float, decimals: int) -> _Raw:
    x = float(x)
    if not math.isfinite(x):
        x = 0.0
    if decimals <= 0:
        v = int(round(x))
        return _Raw("0" if v == 0 else str(v))
    s = f"{round(x, decimals):.{decimals}f}".rstrip("0").rstrip(".")
    if s in ("-0", "", "-"):
        s = "0"
    return _Raw(s)


def _mm(x: float) -> _Raw:
    return _fmt(x, 0)


def _emit(o: Any) -> str:
    """Compact JSON with our number formatting (json.dumps would print 0.030000000000000002 or 1e-05)."""
    if isinstance(o, _Raw):
        return str(o)
    if isinstance(o, bool):
        return "1" if o else "0"
    if isinstance(o, (int, np.integer)):
        return str(int(o))
    if isinstance(o, (float, np.floating)):
        return str(_fmt(float(o), 3))
    if isinstance(o, str):
        return json.dumps(o, ensure_ascii=True)
    if isinstance(o, dict):
        return "{" + ",".join(json.dumps(str(k)) + ":" + _emit(v) for k, v in o.items()) + "}"
    if isinstance(o, (list, tuple)):
        return "[" + ",".join(_emit(v) for v in o) + "]"
    if o is None:
        return "null"
    raise TypeError(f"cannot emit {type(o)}")


def _safe_name(name: str, taken: set) -> str:
    s = str(name)
    if not NAME_RE.match(s):
        s = re.sub(r"[^A-Za-z0-9_.\-]", "_", s) or "panel"
    base, k = s, 1
    while s in taken:
        s = f"{base}_{k}"
        k += 1
    taken.add(s)
    return s


def reflect_points(P: Any, point: Sequence[float], direction: Sequence[float]) -> np.ndarray:
    """Reflect point(s) about the line through `point` with direction `direction`."""
    p = np.asarray(point, dtype=float)
    d = unit(np.asarray(direction, dtype=float))
    X = np.asarray(P, dtype=float) - p
    proj = X @ d
    return p + 2.0 * np.multiply.outer(proj, d) - X


def _reflect_edge(e: Edge, point, direction) -> Edge:
    pts = [reflect_points(q, point, direction) for q in e.pts]
    if isinstance(e, Arc):
        return Arc(pts[0], pts[1], e.radius, e.large_arc, "left" if e.center_side == "right" else "right")
    if isinstance(e, CubicBezier):
        return CubicBezier(*pts)
    if isinstance(e, QuadBezier):
        return QuadBezier(*pts)
    return Line(pts[0], pts[-1])


def mirrored_placement(placement: Dict[str, Any]) -> Dict[str, Any]:
    """Heuristic 3D placement of a mirrored panel: reflect about the body's sagittal (YZ) plane."""
    if not placement or "translation" not in placement:
        return {}
    t = list(placement["translation"])
    r = list(placement.get("rotation", [0, 0, 0]))
    return {"translation": [-float(t[0]), float(t[1]), float(t[2])],
            "rotation": [float(r[0]), -float(r[1]), -float(r[2])]}


def mirror_panel(panel_a: Panel, name_b: str, axis: Dict[str, Any], placement: bool = True
                 ) -> Tuple[Panel, Dict[int, int], Dict[int, int]]:
    """Canonical reconstruction of the mirror image of `panel_a` (a closed loop) about `axis`.

    The reflection reverses orientation, so the loop is reversed to stay CCW:
        b-edge j  <->  a-edge n-1-j          b-vertex j = start of b-edge j  <->  a-vertex end(a-edge n-1-j)
    Returns (panel_b, edge_map a->b, vertex_map a->b). Arcs keep radius, large_arc and centre side
    (reflection and reversal each flip the side). Used by `text_to_pattern` (compact mirror mode) and by the
    synthetic data generator, so both sides agree on panel_b's indexing.
    """
    point, direction = axis["point"], axis["dir"]
    n = panel_a.n_edges()
    eps_a = panel_a.endpoints
    V_b = np.zeros((n, 2))
    edges_b: List[Edge] = []
    edge_map: Dict[int, int] = {}
    vertex_map: Dict[int, int] = {}
    for j in range(n):
        k = n - 1 - j
        e = _reflect_edge(panel_a.edges[k], point, direction).reversed()
        edges_b.append(e)
        edge_map[k] = j
        vertex_map[eps_a[k][1]] = j
        V_b[j] = reflect_points(panel_a.vertices[eps_a[k][1]], point, direction)
    eps_b = [(j, (j + 1) % n) for j in range(n)]
    roles = [panel_a.roles[n - 1 - j] for j in range(n)] if len(panel_a.roles) == n else []
    sas = [panel_a.sa_mm[n - 1 - j] for j in range(n)] if len(panel_a.sa_mm) == n else []
    pb = Panel(name_b, V_b, eps_b, edges_b, mirrored_placement(panel_a.placement) if placement else {},
               roles, sas, panel_a.label, {"mirror_of": panel_a.name})
    pb.sync_edges()
    return pb, edge_map, vertex_map


def _canonical_panel(panel: Panel) -> Tuple[np.ndarray, Optional[List[Tuple[int, int]]], Dict[int, int]]:
    """(vertices in canonical order, explicit endpoints or None, old->new vertex index map)."""
    n = panel.n_edges()
    if n >= 3 and len(panel.endpoints) == n and panel.is_loop():
        starts = [int(panel.endpoints[k][0]) for k in range(n)]
        if len(set(starts)) == n:
            V = np.asarray([panel.vertices[i] for i in starts], dtype=float)
            return V, None, {old: k for k, old in enumerate(starts)}
    return np.asarray(panel.vertices, dtype=float), [tuple(map(int, ep)) for ep in panel.endpoints], \
        {i: i for i in range(len(panel.vertices))}


def _canon_copy(panel: Panel, V: np.ndarray, eps: Optional[List[Tuple[int, int]]]) -> Panel:
    n = panel.n_edges()
    endpoints = eps if eps is not None else [(k, (k + 1) % n) for k in range(n)]
    p = Panel(panel.name, V.copy(), list(endpoints), [e.copy() for e in panel.edges], dict(panel.placement),
              list(panel.roles), list(panel.sa_mm), panel.label, dict(panel.meta))
    return p


def _match_panel(recon: Panel, orig: Panel, tol: float) -> Optional[Tuple[Dict[int, int], Dict[int, int]]]:
    """Edge and vertex correspondence orig -> recon when `orig` equals `recon` geometrically within tol."""
    if recon.n_edges() != orig.n_edges():
        return None
    emap: Dict[int, int] = {}
    used = set()
    for j, e in enumerate(orig.edges):
        hit = None
        for jj, f in enumerate(recon.edges):
            if jj in used or f.kind != e.kind:
                continue
            if np.linalg.norm(e.start - f.start) > tol or np.linalg.norm(e.end - f.end) > tol:
                continue
            if np.linalg.norm(np.asarray(e.point(0.5)).reshape(2) - np.asarray(f.point(0.5)).reshape(2)) > 2 * tol:
                continue
            hit = jj
            break
        if hit is None:
            return None
        emap[j] = hit
        used.add(hit)
    vmap: Dict[int, int] = {}
    for i, v in enumerate(orig.vertices):
        d = np.linalg.norm(recon.vertices - v, axis=1)
        k = int(np.argmin(d))
        if d[k] <= tol:
            vmap[i] = k
    return emap, vmap


# =============================================================================================
# encoding
# =============================================================================================
def arc_sagitta(e: Arc) -> float:
    """Signed sagitta of an arc (mm): positive when it bulges to the right of travel, |s| > chord/2 when large."""
    h = 0.5 * e.chord()
    R = max(float(e.radius), h + 1e-9)
    d = math.sqrt(max(R * R - h * h, 0.0))
    a = R + d if e.large_arc else R - d
    bulge_right = (e.center_side == "right") if e.large_arc else (e.center_side == "left")
    return a if bulge_right else -a


def arc_from_sagitta(S: np.ndarray, E: np.ndarray, s: float) -> Edge:
    """Inverse of `arc_sagitta` on the chord S -> E; s == 0 is a straight edge."""
    h = 0.5 * float(np.linalg.norm(np.asarray(E, float) - np.asarray(S, float)))
    a = abs(float(s))
    if a < 1e-9:
        return Line(S, E)
    if h < 1e-9:
        raise ValueError("arc with coincident endpoints")
    R = (a * a + h * h) / (2.0 * a)
    large = a > h
    bulge_right = s > 0
    centre_right = bulge_right if large else not bulge_right
    return Arc(S, E, R, large, "right" if centre_right else "left")


def _edge_tokens(e: Edge, S: np.ndarray, E: np.ndarray) -> list:
    """Edge parameters relative to the ROUNDED endpoints S, E (so decoding error stays <= 0.5 mm/axis)."""
    if isinstance(e, Arc):
        sg = _fmt(arc_sagitta(e), SAGITTA_DECIMALS)
        return ["line"] if sg == "0" else ["arc", sg]   # |s| < 0.05 mm: a line, so encode(decode(text)) == text
    if isinstance(e, CubicBezier):
        c1, c2 = e.pts[1] - S, e.pts[2] - E
        return ["cubic", [_mm(c1[0]), _mm(c1[1])], [_mm(c2[0]), _mm(c2[1])]]
    if isinstance(e, QuadBezier):
        c = e.pts[1] - 0.5 * (S + E)
        return ["quad", [_mm(c[0]), _mm(c[1])]]
    return ["line"]


def pattern_to_obj(pattern: Pattern, graph: Optional[ConstraintGraph] = None, compact_mirror: bool = False, *,
                   canonical: bool = True, include_roles: bool = True, include_placement: bool = True,
                   mirror_tol_mm: float = 0.5, stitch_lengths: bool = False) -> Dict[str, Any]:
    """Ordered dict of the SGSL object (numbers pre-formatted). `pattern_to_text` emits it.
    stitch_lengths (F1, D-030 §4): each stitch also carries the arc lengths of its two edges in mm (0.1 mm),
    [a, b, flip, len_a, len_b]; input geometry only, the decoder ignores the extra items."""
    graph = graph if graph is not None else ConstraintGraph()
    taken: set = set()
    pname = {n: _safe_name(n, taken) for n in pattern.panels}
    qtaken: set = set()
    qname = {n: _safe_name(n, qtaken) for n in graph.quantities}

    canon: Dict[str, Panel] = {}
    explicit: Dict[str, Optional[List[Tuple[int, int]]]] = {}
    emap: Dict[str, Dict[int, int]] = {}
    vmap: Dict[str, Dict[int, int]] = {}
    for n, p in pattern.panels.items():
        V, eps, vm = _canonical_panel(p)
        canon[n] = _canon_copy(p, V, eps)
        explicit[n] = eps
        emap[n] = {i: i for i in range(p.n_edges())}
        vmap[n] = vm

    # ---- compact mirror: drop panel_b when it is the canonical reflection of panel_a ----------------
    dropped: Dict[str, str] = {}
    if compact_mirror:
        sources = set()
        for c in graph.by_type("mirror"):
            a, b = c.args["panel_a"], c.args["panel_b"]
            if a not in canon or b not in canon or a == b or a in dropped or b in dropped or b in sources:
                continue
            if explicit[a] is not None or explicit[b] is not None:
                continue
            try:
                recon, _, _ = mirror_panel(canon[a], b, c.args["axis"], placement=False)
            except Exception:  # noqa: BLE001 - degenerate axis etc.
                continue
            m = _match_panel(recon, canon[b], mirror_tol_mm)
            if m is None:
                continue
            em, vm = m
            emap[b] = {old: em[old] for old in emap[b]}
            vmap[b] = {old: vm[new] for old, new in vmap[b].items() if new in vm}
            dropped[b] = a
            sources.add(a)

    def eref(ref) -> Optional[list]:
        p, i = ref[0], int(ref[1])
        if p not in canon or i not in emap[p]:
            return None
        return [pname[p], emap[p][i]]

    def vref(p: str, i: int) -> Optional[int]:
        if p not in canon or int(i) not in vmap[p]:
            return None
        return vmap[p][int(i)]

    # ---- panels ---------------------------------------------------------------------------------
    panels_out = []
    order = sorted(canon) if canonical else list(canon)
    for n in order:
        if n in dropped:
            continue
        p = canon[n]
        Vr = np.round(p.vertices)
        d: Dict[str, Any] = {"name": pname[n], "verts": [[_mm(x), _mm(y)] for x, y in Vr]}
        edges = []
        for e, (i, j) in zip(p.edges, p.endpoints):
            edges.append(_edge_tokens(e, Vr[i], Vr[j]))
        d["edges"] = edges
        if explicit[n] is not None:
            d["ep"] = [[int(i), int(j)] for i, j in explicit[n]]
        if include_roles and any(r != "unknown" for r in p.roles):
            d["roles"] = [r if r in ROLES else "unknown" for r in p.roles]
        if include_placement and p.placement and "translation" in p.placement:
            t = p.placement["translation"]
            r = p.placement.get("rotation", [0, 0, 0])
            d["place"] = [_mm(t[0]), _mm(t[1]), _mm(t[2]), _mm(r[0]), _mm(r[1]), _mm(r[2])]
        panels_out.append(d)

    # ---- stitches -------------------------------------------------------------------------------
    stitches_out = []
    for s in pattern.stitches:
        a, b = eref(s.a), eref(s.b)
        if a is None or b is None:
            continue
        st = [a, b, 1 if s.flip else 0]
        if stitch_lengths:
            st += [_fmt(canon[s.a[0]].edges[int(s.a[1])].length(), 1),
                   _fmt(canon[s.b[0]].edges[int(s.b[1])].length(), 1)]
        stitches_out.append(st)
    if canonical:
        stitches_out.sort(key=lambda t: (t[0][0], t[0][1], t[1][0], t[1][1]))

    # ---- constraints ----------------------------------------------------------------------------
    cons_out = []
    for c in graph.constraints:
        t = _encode_constraint(c, eref, vref, pname, qname)
        if t is not None:
            cons_out.append(t)
    if canonical:
        cons_out.sort(key=lambda t: (CONSTRAINT_TOKENS.index(t[0]), _emit(t)))

    quants_out = []
    for qn, q in graph.quantities.items():
        refs = []
        for r in q.refs:
            if isinstance(r, (list, tuple)) and len(r) == 2 and isinstance(r[0], str):
                if q.kind == "vertex_distance":
                    vi = vref(r[0], r[1])
                    refs.append([pname.get(r[0], r[0]), vi if vi is not None else int(r[1])])
                else:
                    er = eref(r)
                    refs.append(er if er is not None else [pname.get(r[0], r[0]), int(r[1])])
            elif isinstance(r, str):
                refs.append(pname.get(r, r))
            elif isinstance(r, (int, np.integer)):
                refs.append(int(r))
        quants_out.append([qname[qn], q.kind if NAME_RE.match(str(q.kind)) else "unknown", refs])
    if canonical:
        quants_out.sort(key=lambda t: t[0])

    meta = {"units": "mm", "n_panels": len(panels_out), "n_stitches": len(stitches_out),
            "compact_mirror": 1 if compact_mirror else 0}
    return {"meta": meta, "panels": panels_out, "stitches": stitches_out, "constraints": cons_out,
            "quantities": quants_out}


def _encode_constraint(c: Constraint, eref, vref, pname, qname) -> Optional[list]:
    a = c.args
    try:
        if c.type in SEAM_TYPES:
            A, B = eref(a["a"]), eref(a["b"])
            if A is None or B is None:
                return None
            if c.type == "seam_equal":
                return ["seam_equal", A, B]
            if c.type == "ease":
                return ["ease", A, B, _fmt(a["r_max"], RATIO_DECIMALS)]
            return ["gather", A, B, _fmt(a["r"], RATIO_DECIMALS)]
        if c.type == "mirror":
            pa, pb = a["panel_a"], a["panel_b"]
            if pa not in pname or pb not in pname:
                return None
            ax = a["axis"]
            return ["mirror", pname[pa], pname[pb], [_mm(ax["point"][0]), _mm(ax["point"][1])],
                    [_fmt(ax["dir"][0], DIR_DECIMALS), _fmt(ax["dir"][1], DIR_DECIMALS)]]
        if c.type == "dart":
            L1, L2 = eref(a["leg1"]), eref(a["leg2"])
            ap = a["apex"]
            v = vref(ap[0], ap[1])
            if L1 is None or L2 is None or v is None:
                return None
            return ["dart", L1, L2, [pname[ap[0]], v]]
        if c.type == "dimension":
            q = a["quantity"]
            out = ["dimension", qname.get(q, q if NAME_RE.match(str(q)) else "q"),
                   _fmt(a["value"], VALUE_DECIMALS), 1 if c.soft else 0]
            if a.get("expr"):
                out.append(str(a["expr"]))
            return out
        if c.type == "tangent":
            v = vref(a["panel"], a["vertex"])
            return None if v is None else ["tangent", pname[a["panel"]], v]
        if c.type == "notch_pair":
            A, B = eref(a["a"]), eref(a["b"])
            if A is None or B is None:
                return None
            return ["notch_pair", A, _fmt(a["s"], FRACTION_DECIMALS), B, _fmt(a["t"], FRACTION_DECIMALS)]
        if c.type == "grain":
            if a["panel"] not in pname:
                return None
            return ["grain", pname[a["panel"]], [_fmt(a["dir"][0], DIR_DECIMALS), _fmt(a["dir"][1], DIR_DECIMALS)]]
        if c.type == "fold":
            E = eref((a["panel"], a["edge"]))
            return None if E is None else ["fold", E[0], E[1]]
    except (KeyError, TypeError, IndexError, ValueError):
        return None
    return None


def pattern_to_text(pattern: Pattern, graph: Optional[ConstraintGraph] = None, compact_mirror: bool = False,
                    **kw) -> str:
    """Serialise a pattern + constraint graph to SGSL text (see module docstring). Keyword options:
    canonical (sort panels/stitches/constraints, default True), include_roles, include_placement, mirror_tol_mm."""
    return _emit(pattern_to_obj(pattern, graph, compact_mirror, **kw))


def geometry_text(pattern: Pattern, graph: Optional[ConstraintGraph] = None, **kw) -> str:
    """Geometry-only SGSL (meta, panels, stitches) used as the input of the constraint-only task."""
    o = pattern_to_obj(pattern, graph, False, **kw)
    return _emit({"meta": o["meta"], "panels": o["panels"], "stitches": o["stitches"]})


def constraints_text(pattern: Pattern, graph: ConstraintGraph, **kw) -> str:
    """Constraint-only SGSL target ({"constraints":[...],"quantities":[...]}), indices as in `geometry_text`."""
    o = pattern_to_obj(pattern, graph, False, **kw)
    return _emit({"constraints": o["constraints"], "quantities": o["quantities"]})


# =============================================================================================
# tolerant JSON parsing
# =============================================================================================
_FENCE_RE = re.compile(r"```(?:json)?", re.IGNORECASE)


def parse_json_tolerant(text: Any) -> Tuple[Any, List[str]]:
    """Parse the first JSON object in `text`; repair truncation/garbage by cutting back to the last complete
    element before the first syntax error and closing the open brackets. Returns (obj | None, problems)."""
    problems: List[str] = []
    if not isinstance(text, str):
        try:
            text = text.decode("utf-8", "replace")  # type: ignore[union-attr]
        except Exception:  # noqa: BLE001
            return None, [f"reject: input is not text ({type(text).__name__})"]
    s = _FENCE_RE.sub("", text)
    start = s.find("{")
    if start < 0:
        return None, ["reject: no JSON object found"]
    if s[:start].strip():
        problems.append("leading text before JSON ignored")
    s = s[start:]
    try:
        obj, end = json.JSONDecoder().raw_decode(s)
        if s[end:].strip():
            problems.append("trailing text after JSON ignored")
        return obj, problems
    except json.JSONDecodeError as err:
        err_pos = err.pos
    obj = _repair_json(s, err_pos)
    if obj is None:
        problems.append(f"reject: unrepairable JSON (syntax error at char {err_pos})")
        return None, problems
    problems.append(f"repaired malformed/truncated JSON (syntax error at char {err_pos} of {len(s)})")
    return obj, problems


def _repair_json(s: str, err_pos: int, max_tries: int = 200) -> Any:
    stack: List[str] = []
    in_str = esc = False
    cuts: List[Tuple[int, str]] = []
    close = {"[": "]", "{": "}"}
    for i, ch in enumerate(s):
        if i > err_pos:
            break
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "[{":
            stack.append(ch)
        elif ch in "]}":
            if not stack or close[stack[-1]] != ch:
                break
            stack.pop()
            cuts.append((i + 1, "".join(close[c] for c in reversed(stack))))
            if not stack:
                break
        elif ch == ",":
            cuts.append((i, "".join(close[c] for c in reversed(stack))))
    for pos, closers in reversed(cuts[-max_tries:]):
        try:
            return json.loads(s[:pos] + closers)
        except json.JSONDecodeError:
            continue
    return None


# =============================================================================================
# decoding
# =============================================================================================
def is_rejected(problems: Iterable[str]) -> bool:
    return any(str(p).startswith("reject:") for p in problems)


# D-026 (iron rule 2): one declared seam relation per stitch. A stitch without one, or an edge declared in two seam
# relations (the decoder skips the second), makes a constrained prediction a schema rejection in sewability counts.
SCHEMA_VIOLATION_MARKERS = ("has no seam relation", "already in seam relation", "in two seam relations")
GATHER_BELOW_FLOOR = "declared gather below floor"   # D-027: names the dropped relation behind a D-026 rejection


def schema_violations(problems: Iterable[str]) -> List[str]:
    return [str(p) for p in problems if any(m in str(p) for m in SCHEMA_VIOLATION_MARKERS)]


def _num(x: Any) -> float:
    if isinstance(x, bool):
        return float(x)
    v = float(x)
    if not math.isfinite(v):
        raise ValueError("non-finite number")
    return v


def _pt(x: Any) -> np.ndarray:
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        raise ValueError(f"expected [x, y], got {str(x)[:40]}")
    return np.array([_num(x[0]), _num(x[1])])


def _decode_edge(tok: Any, S: np.ndarray, E: np.ndarray) -> Edge:
    if isinstance(tok, str):
        tok = [tok]
    if isinstance(tok, dict):  # tolerate {"type": ..., ...}
        tok = [tok.get("type", "line")] + list(tok.get("params", []))
    if not isinstance(tok, (list, tuple)) or not tok:
        raise ValueError("edge must be a non-empty list")
    t = str(tok[0])
    if t in ("line", "l"):
        return Line(S, E)
    if t in ("quad", "quadratic", "q"):
        return QuadBezier(S, 0.5 * (S + E) + _pt(tok[1]), E)
    if t in ("cubic", "c"):
        return CubicBezier(S, S + _pt(tok[1]), E + _pt(tok[2]), E)
    if t in ("arc", "a") and len(tok) == 2:      # v2: signed sagitta (D-042)
        return arc_from_sagitta(S, E, _num(tok[1]))
    if t in ("arc", "a"):                        # v1: [radius, large_arc, side], kept for the v1 sets
        r = _num(tok[1])
        if r <= 0:
            raise ValueError("arc radius must be positive")
        large = bool(int(_num(tok[2]))) if len(tok) > 2 else False
        side = "left" if (len(tok) > 3 and str(tok[3]).upper().startswith("L")) else "right"
        return Arc(S, E, r, large, side)
    raise ValueError(f"unknown edge type {t!r}")


def _decode_panel(d: Any, problems: List[str], idx: int) -> Optional[Panel]:
    if not isinstance(d, dict):
        problems.append(f"panel #{idx}: not an object, skipped")
        return None
    name = d.get("name")
    if not isinstance(name, str) or not name:
        problems.append(f"panel #{idx}: missing name, skipped")
        return None
    try:
        V = np.asarray([_pt(v) for v in d.get("verts", d.get("vertices", []))], dtype=float).reshape(-1, 2)
    except (ValueError, TypeError) as e:
        problems.append(f"panel {name}: bad vertices ({e}), skipped")
        return None
    n = len(V)
    if n < 3:
        problems.append(f"panel {name}: fewer than 3 vertices, skipped")
        return None
    toks = d.get("edges", [])
    if not isinstance(toks, list):
        toks = []
    eps_raw = d.get("ep")
    if eps_raw is not None:
        try:
            eps = [(int(a), int(b)) for a, b in eps_raw]
            if any(not (0 <= i < n and 0 <= j < n) for i, j in eps):
                raise ValueError("endpoint index out of range")
        except (ValueError, TypeError):
            problems.append(f"panel {name}: bad explicit endpoints, using canonical loop")
            eps = [(k, (k + 1) % n) for k in range(n)]
    else:
        eps = [(k, (k + 1) % n) for k in range(n)]
    if len(toks) < len(eps):
        problems.append(f"panel {name}: {len(toks)} edges for {len(eps)} loop edges, padded with lines")
    elif len(toks) > len(eps):
        problems.append(f"panel {name}: {len(toks)} edges for {len(eps)} loop edges, extra edges dropped")
    edges: List[Edge] = []
    for k, (i, j) in enumerate(eps):
        S, E = V[i], V[j]
        if k < len(toks):
            try:
                edges.append(_decode_edge(toks[k], S, E))
                continue
            except (ValueError, TypeError, IndexError) as e:
                problems.append(f"panel {name} edge {k}: {e}; replaced by a line")
        edges.append(Line(S, E))
    roles = d.get("roles")
    if isinstance(roles, list) and len(roles) == len(edges):
        roles = [r if r in ROLES else "unknown" for r in roles]
    else:
        if roles is not None:
            problems.append(f"panel {name}: roles length mismatch, set to unknown")
        roles = ["unknown"] * len(edges)
    placement: Dict[str, Any] = {}
    pl = d.get("place")
    if pl is not None:
        try:
            pl = [_num(x) for x in pl]
            if len(pl) != 6:
                raise ValueError
            placement = {"translation": pl[:3], "rotation": pl[3:]}
        except (ValueError, TypeError):
            problems.append(f"panel {name}: bad placement ignored")
    p = Panel(name, V, eps, edges, placement, roles, [], "", {})
    try:
        if p.area() <= 0:
            problems.append(f"panel {name}: loop is not CCW (signed area <= 0)")
    except Exception:  # noqa: BLE001
        problems.append(f"panel {name}: degenerate outline")
    return p


class _Refs:
    def __init__(self, panels: Dict[str, Panel]):
        self.panels = panels

    def edge(self, x: Any) -> Tuple[str, int]:
        if not isinstance(x, (list, tuple)) or len(x) != 2 or not isinstance(x[0], str):
            raise ValueError(f"bad edge ref {str(x)[:40]}")
        p, i = x[0], int(x[1])
        if p not in self.panels:
            raise ValueError(f"unknown panel {p!r}")
        if not (0 <= i < self.panels[p].n_edges()):
            raise ValueError(f"edge {i} out of range for {p}")
        return (p, i)

    def vertex(self, p: Any, i: Any) -> Tuple[str, int]:
        if not isinstance(p, str) or p not in self.panels:
            raise ValueError(f"unknown panel {p!r}")
        i = int(i)
        if not (0 <= i < len(self.panels[p].vertices)):
            raise ValueError(f"vertex {i} out of range for {p}")
        return (p, i)

    def panel(self, p: Any) -> str:
        if not isinstance(p, str) or p not in self.panels:
            raise ValueError(f"unknown panel {p!r}")
        return p


def _decode_constraint(t: Any, R: _Refs, quantities: Dict[str, Quantity]) -> Constraint:
    if isinstance(t, dict) and "type" in t:   # tolerate the core JSON form
        c = Constraint.from_json({"type": t["type"], "args": t.get("args", {}), "soft": t.get("soft", False)})
        for e in c.edge_refs():
            R.edge(list(e))
        for p in c.panel_refs():
            R.panel(p)
        return c
    if not isinstance(t, (list, tuple)) or not t:
        raise ValueError("constraint must be a non-empty list")
    typ = str(t[0])
    if typ not in CONSTRAINT_TOKENS:
        raise ValueError(f"unknown constraint type {typ!r}")
    soft = False
    if typ == "seam_equal":
        args = {"a": R.edge(t[1]), "b": R.edge(t[2])}
    elif typ == "ease":
        args = {"a": R.edge(t[1]), "b": R.edge(t[2]), "r_max": _num(t[3])}
    elif typ == "gather":
        args = {"a": R.edge(t[1]), "b": R.edge(t[2]), "r": _num(t[3])}
    elif typ == "mirror":
        args = {"panel_a": R.panel(t[1]), "panel_b": R.panel(t[2]),
                "axis": {"point": _pt(t[3]).tolist(), "dir": _pt(t[4]).tolist()}}
        if np.linalg.norm(args["axis"]["dir"]) < 1e-9:
            raise ValueError("mirror axis direction is zero")
    elif typ == "dart":
        ap = t[3]
        if not isinstance(ap, (list, tuple)) or len(ap) != 2:
            raise ValueError("dart apex must be [panel, vertex]")
        args = {"leg1": R.edge(t[1]), "leg2": R.edge(t[2]), "apex": R.vertex(ap[0], ap[1])}
    elif typ == "dimension":
        q = str(t[1])
        args = {"quantity": q, "value": _num(t[2])}
        soft = bool(int(_num(t[3]))) if len(t) > 3 else False
        if len(t) > 4 and isinstance(t[4], str):
            args["expr"] = t[4]
        if q not in quantities:
            raise ValueError(f"dimension on undeclared quantity {q!r}")
    elif typ == "tangent":
        p, v = R.vertex(t[1], t[2])
        args = {"panel": p, "vertex": v}
    elif typ == "notch_pair":
        args = {"a": R.edge(t[1]), "s": _num(t[2]), "b": R.edge(t[3]), "t": _num(t[4])}
        if not (0.0 <= args["s"] <= 1.0 and 0.0 <= args["t"] <= 1.0):
            raise ValueError("notch fractions must lie in [0, 1]")
    elif typ == "grain":
        d = _pt(t[2])
        if np.linalg.norm(d) < 1e-9:
            raise ValueError("grain direction is zero")
        args = {"panel": R.panel(t[1]), "dir": unit(d).tolist()}
    else:  # fold
        p, e = R.edge([t[1], t[2]])
        args = {"panel": p, "edge": e}
    c = Constraint(typ, args, soft=soft)
    c.validate()
    return c


def _decode_quantity(t: Any, R: _Refs) -> Quantity:
    if isinstance(t, dict):
        t = [t.get("name"), t.get("kind"), t.get("refs", [])]
    if not isinstance(t, (list, tuple)) or len(t) < 3 or not isinstance(t[0], str):
        raise ValueError("quantity must be [name, kind, refs]")
    refs: List[Any] = []
    for r in (t[2] if isinstance(t[2], list) else []):
        if isinstance(r, list) and len(r) == 2 and isinstance(r[0], str):
            if t[1] == "vertex_distance":
                refs.append(R.vertex(r[0], r[1]))
            else:
                refs.append(R.edge(r))
        elif isinstance(r, str):
            refs.append(R.panel(r))
        else:
            refs.append(r)
    return Quantity(str(t[0]), str(t[1]), refs)


def text_to_pattern(text: Any, *, geometry_text: Optional[str] = None, provenance: str = "predicted",
                    name: str = "generated", mirror_placement: bool = True
                    ) -> Tuple[Pattern, ConstraintGraph, List[str]]:
    """Parse SGSL text into (Pattern, ConstraintGraph, problems). Never raises.

    geometry_text: for the constraint-only task, the SGSL geometry the constraints refer to; panels and
    stitches are taken from it and constraints/quantities from `text`.
    Rejected outputs (no panel or no stitch survives) carry a problem starting with "reject:" and
    `pattern.meta["rejected"] = True`; the partial pattern/graph are still returned.
    """
    problems: List[str] = []
    graph = ConstraintGraph(meta={"source": "gen", "format": FORMAT_VERSION})
    pattern = Pattern(name, {}, [], "mm", {"source": "gen", "format": FORMAT_VERSION, "rejected": False})
    try:
        return _text_to_pattern(text, geometry_text, provenance, mirror_placement, pattern, graph, problems)
    except Exception as e:  # noqa: BLE001 - the contract is "never raises"
        problems.append(f"reject: internal decoding error {type(e).__name__}: {e}")
        pattern.meta["rejected"] = True
        return pattern, graph, problems


def _text_to_pattern(text, geometry_text, provenance, mirror_placement, pattern, graph, problems):
    obj, pr = parse_json_tolerant(text)
    if geometry_text is None:
        problems.extend(pr)
    else:
        # constraint-only task: rejection depends on the geometry, an unparseable constraint text is a problem
        problems.extend("constraints: " + p.replace("reject: ", "") for p in pr)
        gobj, gpr = parse_json_tolerant(geometry_text)
        problems.extend(gpr)
        merged = dict(gobj) if isinstance(gobj, dict) else None
        if merged is not None:
            merged["constraints"], merged["quantities"] = [], []
            if isinstance(obj, dict):
                for k in ("constraints", "quantities"):
                    if k in obj:
                        merged[k] = obj[k]
        obj = merged
    if not isinstance(obj, dict):
        if not is_rejected(problems):
            problems.append("reject: top level is not a JSON object")
        pattern.meta["rejected"] = True
        return pattern, graph, problems
    meta = obj.get("meta", {}) if isinstance(obj.get("meta"), dict) else {}
    pattern.meta["compact_mirror"] = bool(meta.get("compact_mirror", 0))

    # ---- panels -------------------------------------------------------------------------------
    raw_panels = obj.get("panels", [])
    if isinstance(raw_panels, dict):  # tolerate {name: panel}
        raw_panels = [dict(v, name=k) if isinstance(v, dict) else v for k, v in raw_panels.items()]
    if not isinstance(raw_panels, list):
        raw_panels = []
    for k, d in enumerate(raw_panels):
        p = _decode_panel(d, problems, k)
        if p is None:
            continue
        if p.name in pattern.panels:
            problems.append(f"panel {p.name}: duplicate name, later copy skipped")
            continue
        pattern.panels[p.name] = p
    n_declared = meta.get("n_panels")
    if isinstance(n_declared, int) and n_declared != len(raw_panels):
        problems.append(f"meta.n_panels={n_declared} but {len(raw_panels)} panels present (truncated?)")

    # ---- compact mirror reconstruction (before references are checked) -------------------------
    raw_cons = obj.get("constraints", [])
    raw_cons = raw_cons if isinstance(raw_cons, list) else []
    reconstructed = []
    recon_vmaps: Dict[Tuple[str, str], Dict[str, int]] = {}
    for t in raw_cons:
        if not (isinstance(t, (list, tuple)) and len(t) >= 5 and t[0] == "mirror"):
            continue
        a, b = t[1], t[2]
        if not isinstance(a, str) or not isinstance(b, str) or b in pattern.panels:
            continue
        if a not in pattern.panels:
            continue
        try:
            axis = {"point": _pt(t[3]).tolist(), "dir": _pt(t[4]).tolist()}
            if not pattern.panels[a].is_loop():
                raise ValueError("source panel is not a closed loop")
            pb, _, vmap_ab = mirror_panel(pattern.panels[a], b, axis, placement=mirror_placement)
            recon_vmaps[(a, b)] = {str(vb): int(va) for va, vb in vmap_ab.items()}
            if mirror_placement and pb.placement:
                pb.meta["placement_source"] = "mirror_heuristic"
            pattern.panels[b] = pb
            reconstructed.append(b)
        except (ValueError, TypeError, KeyError) as e:
            problems.append(f"mirror {a}->{b}: reconstruction failed ({e})")
    pattern.meta["reconstructed_mirror"] = reconstructed

    R = _Refs(pattern.panels)

    # ---- stitches -----------------------------------------------------------------------------
    raw_st = obj.get("stitches", [])
    raw_st = raw_st if isinstance(raw_st, list) else []
    stitched = set()
    for k, t in enumerate(raw_st):
        try:
            if isinstance(t, dict):
                t = [t.get("a"), t.get("b"), t.get("flip", 1)]
            a, b = R.edge(t[0]), R.edge(t[1])
            if a == b:
                raise ValueError("stitch joins an edge to itself")
            flip = bool(int(_num(t[2]))) if len(t) > 2 else True
            if a in stitched or b in stitched:
                problems.append(f"stitch #{k}: edge already stitched (multi-stitch edge, kept)")
            stitched.update((a, b))
            pattern.stitches.append(Stitch(a, b, flip, "unknown", "none",
                                           "declared" if len(t) > 2 else "default"))
        except (ValueError, TypeError, IndexError) as e:
            problems.append(f"stitch #{k}: {e}; skipped")
    n_declared = meta.get("n_stitches")
    if isinstance(n_declared, int) and n_declared != len(raw_st):
        problems.append(f"meta.n_stitches={n_declared} but {len(raw_st)} stitches present (truncated?)")

    # ---- quantities, constraints --------------------------------------------------------------
    raw_q = obj.get("quantities", [])
    for k, t in enumerate(raw_q if isinstance(raw_q, list) else []):
        try:
            q = _decode_quantity(t, R)
            graph.quantities[q.name] = q
        except (ValueError, TypeError, IndexError) as e:
            problems.append(f"quantity #{k}: {e}; skipped")
    n = 0
    seam_edges: Dict[Tuple[str, int], str] = {}
    sub_floor: Dict[frozenset, float] = {}
    for k, t in enumerate(raw_cons):
        try:
            c = _decode_constraint(t, R, graph.quantities)
        except (ValueError, TypeError, IndexError, KeyError, ConstraintError) as e:
            problems.append(f"constraint #{k}: {e}; skipped")
            if isinstance(e, ConstraintError) and isinstance(t, list) and t and t[0] == "gather":
                try:   # r < 1 + GATHER_MIN: remember the pair so the stitch it leaves bare is named (D-027)
                    sub_floor[frozenset((R.edge(t[1]), R.edge(t[2])))] = _num(t[3])
                except (ValueError, TypeError, IndexError, KeyError):
                    pass
            continue
        if c.type in SEAM_TYPES:
            clash = [e for e in c.edge_refs() if e in seam_edges]
            if clash:
                problems.append(f"constraint #{k}: edge {clash[0]} already in seam relation {seam_edges[clash[0]]}; skipped")
                continue
        if c.type == "mirror" and (c.args["panel_a"], c.args["panel_b"]) in recon_vmaps:
            # exact correspondence of the rebuilt panel (b vertex -> a vertex), honoured by the solver
            c.args["vertex_map"] = recon_vmaps[(c.args["panel_a"], c.args["panel_b"])]
        c.provenance = provenance
        c.id = f"p:{n}"
        n += 1
        graph.add(c)
        if c.type in SEAM_TYPES:
            for e in c.edge_refs():
                seam_edges[e] = c.id

    # ---- stitch intent from the declared seam relation (never from geometry) --------------------
    for k, s in enumerate(pattern.stitches):
        rel = graph.seam_relation_for_stitch(s.a, s.b)
        if rel is None:
            r = sub_floor.get(frozenset((s.a, s.b)))
            if r is not None:
                problems.append(f"stitch {k} {s.a}-{s.b} has no seam relation: {GATHER_BELOW_FLOOR} "
                                f"(r={r:g} < {1 + GATHER_MIN:g}, dropped)")
            continue
        s.type = SEAM_TO_STITCH[rel.type]
        s.intent_source = "declared"
        if rel.type == "gather":
            s.meta["ratio"] = float(rel.args["r"])
        if rel.type == "ease":
            s.meta["r_max"] = float(rel.args["r_max"])
        rel.meta["stitch"] = k
    stitch_pairs = {frozenset((tuple(s.a), tuple(s.b))) for s in pattern.stitches}
    for c in graph.by_type(*SEAM_TYPES):
        if frozenset(c.edge_refs()) not in stitch_pairs:
            problems.append(f"{c.id}: seam relation {c.type} {c.edge_refs()} has no stitch")
    problems.extend(graph.validate_against(pattern) if pattern.panels else [])

    if not pattern.panels:
        problems.append("reject: no valid panels")
    if not pattern.stitches:
        problems.append("reject: no valid stitches")
    pattern.meta["rejected"] = is_rejected(problems)
    # dedupe while preserving order
    seen = set()
    problems[:] = [p for p in problems if not (p in seen or seen.add(p))]
    graph.meta["schema_violations"] = schema_violations(problems)   # persisted with the graph (D-026)
    return pattern, graph, problems


# =============================================================================================
# JSON schema (Draft 2020-12) and EBNF grammar
# =============================================================================================
def json_schema(target: str = "full") -> Dict[str, Any]:
    """Draft 2020-12 JSON schema of SGSL for vLLM guided decoding / outlines / XGrammar.
    target: "full" (pattern + constraints) or "constraints" (constraint-only task)."""
    d: Dict[str, Any] = {}
    d["int"] = {"type": "integer"}
    d["uint"] = {"type": "integer", "minimum": 0}
    d["bit"] = {"type": "integer", "enum": [0, 1]}
    d["name"] = {"type": "string", "pattern": "^[A-Za-z0-9_.\\-]+$"}
    d["pt"] = {"type": "array", "prefixItems": [{"$ref": "#/$defs/int"}, {"$ref": "#/$defs/int"}],
               "items": False, "minItems": 2}
    d["vec"] = {"type": "array", "prefixItems": [{"type": "number"}, {"type": "number"}], "items": False, "minItems": 2}
    d["eref"] = {"type": "array", "prefixItems": [{"$ref": "#/$defs/name"}, {"$ref": "#/$defs/uint"}],
                 "items": False, "minItems": 2}

    def tup(*items):
        return {"type": "array", "prefixItems": list(items), "items": False, "minItems": len(items)}

    def const(s):
        return {"const": s}

    d["edge"] = {"oneOf": [
        tup(const("line")),
        tup(const("quad"), {"$ref": "#/$defs/pt"}),
        tup(const("cubic"), {"$ref": "#/$defs/pt"}, {"$ref": "#/$defs/pt"}),
        tup(const("arc"), {"type": "number"}),
    ]}
    d["panel"] = {"type": "object", "properties": {
        "name": {"$ref": "#/$defs/name"},
        "verts": {"type": "array", "items": {"$ref": "#/$defs/pt"}, "minItems": 3},
        "edges": {"type": "array", "items": {"$ref": "#/$defs/edge"}, "minItems": 3},
        "ep": {"type": "array", "items": tup({"$ref": "#/$defs/uint"}, {"$ref": "#/$defs/uint"})},
        "roles": {"type": "array", "items": {"enum": list(ROLES)}},
        "place": {"type": "array", "items": {"$ref": "#/$defs/int"}, "minItems": 6, "maxItems": 6},
    }, "required": ["name", "verts", "edges"], "additionalProperties": False}
    d["stitch"] = tup({"$ref": "#/$defs/eref"}, {"$ref": "#/$defs/eref"}, {"$ref": "#/$defs/bit"})
    E, N, P, V = ({"$ref": "#/$defs/eref"}, {"type": "number"}, {"$ref": "#/$defs/name"}, {"$ref": "#/$defs/vec"})
    U = {"$ref": "#/$defs/uint"}
    d["constraint"] = {"oneOf": [
        tup(const("seam_equal"), E, E),
        tup(const("ease"), E, E, {"type": "number", "minimum": 0, "maximum": 0.5}),
        tup(const("gather"), E, E, {"type": "number", "minimum": 1.1}),
        tup(const("mirror"), P, P, {"$ref": "#/$defs/pt"}, V),
        tup(const("dart"), E, E, E),
        {"type": "array", "prefixItems": [const("dimension"), P, N, {"$ref": "#/$defs/bit"}, {"type": "string"}],
         "items": False, "minItems": 4},
        tup(const("tangent"), P, U),
        tup(const("notch_pair"), E, {"type": "number", "minimum": 0, "maximum": 1}, E,
            {"type": "number", "minimum": 0, "maximum": 1}),
        tup(const("grain"), P, V),
        tup(const("fold"), P, U),
    ]}
    d["quantity"] = tup(P, P, {"type": "array", "items": {"anyOf": [E, P, U]}})
    cons = {"type": "array", "items": {"$ref": "#/$defs/constraint"}}
    quants = {"type": "array", "items": {"$ref": "#/$defs/quantity"}}
    if target == "constraints":
        props = {"constraints": cons, "quantities": quants}
        req = ["constraints", "quantities"]
    else:
        props = {
            "meta": {"type": "object", "properties": {
                "units": {"const": "mm"}, "n_panels": U, "n_stitches": U, "compact_mirror": {"$ref": "#/$defs/bit"}},
                "required": ["units", "n_panels", "n_stitches", "compact_mirror"], "additionalProperties": False},
            "panels": {"type": "array", "items": {"$ref": "#/$defs/panel"}, "minItems": 1},
            "stitches": {"type": "array", "items": {"$ref": "#/$defs/stitch"}, "minItems": 1},
            "constraints": cons, "quantities": quants}
        req = ["meta", "panels", "stitches", "constraints", "quantities"]
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": f"https://sewable.local/schema/{FORMAT_VERSION}-{target}.json",
            "title": f"SGSL {target}", "type": "object", "properties": props, "required": req,
            "additionalProperties": False, "$defs": d}


_EBNF_COMMON = r'''
pt ::= "[" int "," int "]"
vec ::= "[" num "," num "]"
eref ::= "[" name "," uint "]"
constraints ::= "\"constraints\":[" (con ("," con)*)? "]"
con ::= seam_equal | ease | gather | mirror | dart | dimension | tangent | notch_pair | grain | fold
seam_equal ::= "[\"seam_equal\"," eref "," eref "]"
ease ::= "[\"ease\"," eref "," eref "," num "]"
gather ::= "[\"gather\"," eref "," eref "," num "]"
mirror ::= "[\"mirror\"," name "," name "," pt "," vec "]"
dart ::= "[\"dart\"," eref "," eref "," eref "]"
dimension ::= "[\"dimension\"," name "," num "," bit ("," string)? "]"
tangent ::= "[\"tangent\"," name "," uint "]"
notch_pair ::= "[\"notch_pair\"," eref "," num "," eref "," num "]"
grain ::= "[\"grain\"," name "," vec "]"
fold ::= "[\"fold\"," name "," uint "]"
quantities ::= "\"quantities\":[" (qty ("," qty)*)? "]"
qty ::= "[" name "," name ",[" (qref ("," qref)*)? "]]"
qref ::= eref | name | uint
num ::= "-"? uint ("." [0-9]+)?
int ::= "-"? uint
uint ::= "0" | [1-9] [0-9]*
bit ::= "0" | "1"
name ::= "\"" [A-Za-z0-9_.\-]+ "\""
string ::= "\"" strchar* "\""
strchar ::= [^"\\] | "\\" escape
escape ::= ["\\/bfnrt] | "u" hex hex hex hex
hex ::= [0-9a-fA-F]
'''

_EBNF_FULL = r'''root ::= "{" meta "," panels "," stitches "," constraints "," quantities "}"
meta ::= "\"meta\":{\"units\":\"mm\",\"n_panels\":" uint ",\"n_stitches\":" uint ",\"compact_mirror\":" bit "}"
panels ::= "\"panels\":[" panel ("," panel)* "]"
panel ::= "{\"name\":" name ",\"verts\":[" pt ("," pt)* "],\"edges\":[" edge ("," edge)* "]" ep? roles? place? "}"
edge ::= "[\"line\"]" | "[\"quad\"," pt "]" | "[\"cubic\"," pt "," pt "]" | "[\"arc\"," num "]"
ep ::= ",\"ep\":[" pair ("," pair)* "]"
pair ::= "[" uint "," uint "]"
roles ::= ",\"roles\":[" role ("," role)* "]"
role ::= "\"seam\"" | "\"hem\"" | "\"opening\"" | "\"fold\"" | "\"dart_leg\"" | "\"unknown\""
place ::= ",\"place\":[" int "," int "," int "," int "," int "," int "]"
stitches ::= "\"stitches\":[" stitch ("," stitch)* "]"
stitch ::= "[" eref "," eref "," bit "]"
'''

_EBNF_CONS = r'''root ::= "{" constraints "," quantities "}"
'''


def grammar_ebnf(target: str = "full") -> str:
    """EBNF (XGrammar / GBNF dialect) of the canonical, whitespace-free SGSL text.
    target: "full" or "constraints". `sewable.gen.grammar_check` interprets the same text in pure python."""
    head = _EBNF_CONS if target == "constraints" else _EBNF_FULL
    return head + _EBNF_COMMON.lstrip("\n")


# =============================================================================================
# token statistics
# =============================================================================================
_TOK_RE = re.compile(r"\d|[A-Za-z]+|[^\sA-Za-z\d]+|\s+")


def estimate_tokens(text: str) -> int:
    """Tokenizer-free estimate for Qwen-family BPE on SGSL: every digit is one token (Qwen splits numbers
    into single digits), a letter run costs ceil(len/5) and a punctuation run ceil(len/2). Calibrate with
    `token_stats(..., tokenizer=...)` on the server; expect +-25 %."""
    n = 0
    for m in _TOK_RE.finditer(text):
        s = m.group(0)
        if s.isdigit():
            n += 1
        elif s[0].isalpha():
            n += math.ceil(len(s) / 5)
        elif s.isspace():
            n += 1
        else:
            n += math.ceil(len(s) / 2)
    return n


def token_stats(texts: Iterable[str], tokenizer: Any = None, model_id: Optional[str] = None) -> Dict[str, Any]:
    """Token length statistics of SGSL texts. Uses `tokenizer` (an HF tokenizer or any callable returning a
    list) if given, else tries AutoTokenizer.from_pretrained(model_id, local_files_only=True) when
    transformers is importable, else falls back to `estimate_tokens`."""
    texts = list(texts)
    method = "estimate"
    count = estimate_tokens
    if tokenizer is None and model_id:
        try:
            from transformers import AutoTokenizer  # type: ignore
            tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        except Exception:  # noqa: BLE001 - offline / not installed
            tokenizer = None
    if tokenizer is not None:
        if hasattr(tokenizer, "encode"):
            count = lambda t: len(tokenizer.encode(t, add_special_tokens=False))  # noqa: E731
        else:
            count = lambda t: len(tokenizer(t))  # noqa: E731
        method = "tokenizer"
    lens = np.asarray([count(t) for t in texts], dtype=float) if texts else np.zeros(0)
    chars = np.asarray([len(t) for t in texts], dtype=float) if texts else np.zeros(0)
    if not len(lens):
        return {"n": 0, "method": method}
    return {"n": int(len(lens)), "method": method, "mean": float(lens.mean()), "median": float(np.median(lens)),
            "p95": float(np.percentile(lens, 95)), "max": int(lens.max()), "min": int(lens.min()),
            "chars_mean": float(chars.mean()), "chars_max": int(chars.max())}
