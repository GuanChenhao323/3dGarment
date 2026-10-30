"""D1 parser: any supported pattern file -> `sewable.core.Pattern` (mm, CCW loops, provenance in meta).

Supported inputs (dispatch on CONTENT, not only on the extension):

* GarmentCode / GarmentCodeData ``*_specification.json``  -> ``sewable.core.load_garmentcode``
* gslm-lite JSON (our exchange format, ``"format": "gslm-lite"``) -> ``Pattern.from_json``
* PatternGSL-style JSON (meta scale + panel list + index-pair stitches) -> :func:`patterngsl_to_pattern`
* ASTM D6673 / AAMA DXF -> ``sewable.compile.read_dxf`` when that package exists, else the minimal reader
  in this module (layer 1 cut lines, layer 14 sew lines, layer 2 turn points, layer 15 placement text).
  DXF carries no stitches: ``pattern.meta['stitches'] == 'unknown'`` (missing-information policy: report
  unknown, never invent).

Every loader result goes through :func:`normalise`: unit assertion (panel extent 20–5000 mm and median
panel extent 100–1500 mm, bounds shared with ``sewable.core.pattern``; CONVENTIONS §1, D-018),
CCW normalisation with stitch remapping, reference validation and a provenance record in
``pattern.meta['parse']``.

PatternGSL schema assumed here (the paper does not publish a formal schema; see docs/pipeline.md §1)::

    {"meta": {"scale": s, "num_panels": n, "num_samples": Ns, "units": "cm"},     # v_gsl = s * v_local
     "panels": [{"name": "front", "translation": [x, y, z], "rotation": [rx, ry, rz],   # local units, Euler XYZ deg
                 "vertices": [[u, v], ...],                                           # normalised (times s)
                 "edges": [{"endpoints": [i, j],              # optional, default (k, k+1 mod V)
                            "type": "line" | "quadratic" | "cubic" | "arc" | "curve",
                            "params": [[cx, cy]] | [[c1x, c1y], [c2x, c2y]] | [r_rel, large_arc, right],
                            "samples": [[s, t], ...]}]}],     # "curve": Ns points, edge-relative coords
     "stitches": [[[panel_idx, edge_idx], [panel_idx, edge_idx]], ...]   # or {"a": .., "b": .., "flip": ..}
    }

Edge-relative coordinates follow GarmentCode: ``P = S + cx (E - S) + cy rot90(E - S)``.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from ..core import (Pattern, Panel, Stitch, Line, QuadBezier, CubicBezier, Arc, UnitError, FormatError,
                    load_garmentcode, derive_flips_from_placement)
from ..core.geometry import rot90, signed_area
from ..core import pattern as _core_pattern     # unit bounds live there (D-018); read at call time
from ..core.pattern import check_median_extent

_UNIT_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "inch": 25.4}


# =============================================================================================
# dispatch
# =============================================================================================
def detect_format(obj: Union[str, Path, Dict[str, Any]]) -> str:
    """Return one of 'gslm-lite' | 'garmentcode' | 'patterngsl' | 'dxf' | 'unknown'."""
    if isinstance(obj, (str, Path)):
        p = Path(obj)
        head = p.read_bytes()[:4096]
        if p.suffix.lower() == ".dxf" or (b"SECTION" in head and b"ENTITIES" in p.read_bytes()):
            return "dxf"
        try:
            d = json.loads(p.read_text())
        except (UnicodeDecodeError, json.JSONDecodeError):
            return "unknown"
    else:
        d = obj
    if not isinstance(d, dict):
        return "unknown"
    if d.get("format") == "gslm-lite":
        return "gslm-lite"
    if d.get("format") in ("patterngsl", "PatternGSL"):
        return "patterngsl"
    pat = d.get("pattern", d)
    panels = pat.get("panels") if isinstance(pat, dict) else None
    if isinstance(panels, list) and ("meta" in d or "stitches" in d):
        return "patterngsl"
    if isinstance(panels, dict) and panels:
        first = next(iter(panels.values()))
        if isinstance(first, dict) and "edges" in first and "vertices" in first:
            return "garmentcode"
    return "unknown"


def load_any(path: Union[str, Path, Dict[str, Any]], *, name: Optional[str] = None,
             dxf_boundary: str = "sew") -> Pattern:
    """D1 entry point. `path` may also be an already parsed JSON dict (provenance then says so)."""
    fmt = detect_format(path)
    src = str(path) if isinstance(path, (str, Path)) else "<dict>"
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest() if isinstance(path, (str, Path)) else None
    if fmt == "dxf":
        pattern = load_dxf(path, name=name, boundary=dxf_boundary)
    else:
        d = json.loads(Path(path).read_text()) if isinstance(path, (str, Path)) else path
        if name is None and isinstance(path, (str, Path)):
            name = Path(path).name.split(".")[0].replace("_specification", "")
        if fmt == "gslm-lite":
            pattern = Pattern.from_json(d)
            if name and not pattern.name:
                pattern.name = name
        elif fmt == "garmentcode":
            pattern = load_garmentcode(d, name=name)
        elif fmt == "patterngsl":
            pattern = patterngsl_to_pattern(d, name=name)
        else:
            raise FormatError(f"{src}: unrecognised pattern format")
    report = normalise(pattern)
    report.update({"source_format": fmt, "source": src, "sha256": sha})
    pattern.meta.setdefault("parse", {}).update(report)
    return pattern


# =============================================================================================
# normalisation (units, CCW, references, provenance)
# =============================================================================================
def normalise(pattern: Pattern) -> Dict[str, Any]:
    """Assert units, enforce CCW loops (remapping stitches), validate references. Returns a provenance dict."""
    reversed_panels: List[str] = []
    remaps: Dict[str, Dict[int, int]] = {}
    for name, panel in pattern.panels.items():
        if len(panel.edges) < 2:
            raise FormatError(f"panel {name}: fewer than 2 edges")
        ext = panel.bbox()
        lo, hi = _core_pattern.MIN_EXTENT_MM, _core_pattern.MAX_EXTENT_MM
        if max(ext) < lo or max(ext) > hi:
            raise UnitError(f"panel {name}: extent {tuple(round(e, 2) for e in ext)} mm outside "
                            f"[{lo}, {hi}] mm (unit mistake?)")
        if not panel.is_loop():
            raise FormatError(f"panel {name}: edges do not form a closed loop")
        if panel.area() < 0:
            remaps[name] = panel.reverse()
            reversed_panels.append(name)
    check_median_extent(pattern.panels, f"pattern {pattern.name}")
    for k, s in enumerate(pattern.stitches):
        sides = []
        for side in (s.a, s.b):
            pn, ei = side[0], int(side[1])
            if pn not in pattern.panels or not (0 <= ei < pattern.panels[pn].n_edges()):
                raise FormatError(f"stitch {k}: bad reference {side}")
            sides.append((pn, remaps[pn][ei] if pn in remaps else ei))
        one_side = (s.a[0] in remaps) != (s.b[0] in remaps)
        s.a, s.b = sides[0], sides[1]
        if one_side and s.flip_source != "placement":
            # reversing exactly one loop exchanges start/end on that side -> pairing toggles
            s.flip = not s.flip
            s.meta["flip_toggled_by_ccw"] = True
    if reversed_panels and any(p.placement for p in pattern.panels.values()):
        derive_flips_from_placement(pattern)
    stitch_status = "present" if pattern.stitches else pattern.meta.get("stitches", "unknown")
    if not pattern.stitches:
        pattern.meta["stitches"] = "unknown"
    return {"units": "mm", "reversed_panels": reversed_panels, "n_panels": len(pattern.panels),
            "n_stitches": len(pattern.stitches), "stitches": stitch_status,
            "flip_sources": sorted({s.flip_source for s in pattern.stitches})}


# =============================================================================================
# PatternGSL
# =============================================================================================
def _rel(S: np.ndarray, E: np.ndarray, uv) -> np.ndarray:
    d = E - S
    return S + float(uv[0]) * d + float(uv[1]) * rot90(d)


def _abs_to_rel(S: np.ndarray, E: np.ndarray, P: np.ndarray) -> List[float]:
    d = E - S
    L2 = float(d @ d)
    q = P - S
    return [float(q @ d) / L2, float(q @ rot90(d)) / L2]


def fit_cubic(points: np.ndarray, iters: int = 12, overshoot: bool = False):
    """Least-squares cubic Bézier through `points` (fixed endpoints, chord-length parameters refined by
    nearest-point reparametrisation). Returns (curve, max point->curve deviation) or, with `overshoot`,
    (curve, deviation, max curve->polyline distance) — the latter catches a curve fitted across a corner."""
    P = np.asarray(points, float)
    S, E = P[0], P[-1]
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)])
    t = t / t[-1] if t[-1] > 0 else np.linspace(0, 1, len(P))
    c1, c2 = S + (E - S) / 3.0, S + 2.0 * (E - S) / 3.0
    for _ in range(max(1, iters)):
        b1 = 3 * (1 - t) ** 2 * t
        b2 = 3 * (1 - t) * t ** 2
        A = np.stack([b1, b2], axis=1)
        rhs = P - np.outer((1 - t) ** 3, S) - np.outer(t ** 3, E)
        if len(P) >= 4:
            sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
            c1, c2 = sol[0], sol[1]
        else:  # 3 points: put both controls on the quadratic-equivalent position
            q = (P[1] - 0.25 * S - 0.25 * E) / 0.5
            c1, c2 = S + 2.0 / 3.0 * (q - S), E + 2.0 / 3.0 * (q - E)
        cur = CubicBezier(S, c1, c2, E)
        dense_t = np.linspace(0, 1, 2001)
        dense = cur.point(dense_t)
        d2 = ((P[:, None, :] - dense[None, :, :]) ** 2).sum(-1)
        t = dense_t[np.argmin(d2, axis=1)]
        t[0], t[-1] = 0.0, 1.0
    # two-sided (Hausdorff-like) error: input points -> curve and curve -> input polyline
    err_pc = float(np.sqrt(d2.min(axis=1)).max())
    A, B = P[:-1], P[1:]
    AB = B - A
    tt = np.clip(((dense[:, None, :] - A[None]) * AB[None]).sum(-1) / np.maximum((AB * AB).sum(-1), 1e-18)[None], 0, 1)
    proj = A[None] + tt[..., None] * AB[None]
    err_cp = float(np.sqrt(((dense[:, None, :] - proj) ** 2).sum(-1).min(1)).max())
    return (cur, err_pc, err_cp) if overshoot else (cur, err_pc)


def patterngsl_to_pattern(d: Dict[str, Any], name: Optional[str] = None) -> Pattern:
    """Convert a PatternGSL-style dict (schema in the module docstring) into a Pattern in mm."""
    meta = dict(d.get("meta", {}))
    scale = float(meta.get("scale", meta.get("scale_factor", meta.get("sigma_scale", 1.0))))
    if scale <= 0:
        raise FormatError("PatternGSL meta.scale must be > 0")
    unit = meta.get("units", "cm")
    if "units_in_meter" in meta:
        unit_mm = 1000.0 / float(meta["units_in_meter"])
    else:
        if unit not in _UNIT_MM:
            raise UnitError(f"PatternGSL: unknown unit {unit!r}")
        unit_mm = _UNIT_MM[unit]
    f = unit_mm / scale   # normalised -> mm
    tr_f = f if meta.get("translation_normalized", False) else unit_mm
    panels: Dict[str, Panel] = {}
    names: List[str] = []
    fit_errors: Dict[str, float] = {}
    for k, pj in enumerate(d["panels"]):
        pname = str(pj.get("name", pj.get("id", f"panel_{k}")))
        V = np.asarray(pj["vertices"], float) * f
        if V.ndim != 2 or len(V) < 3:
            raise FormatError(f"PatternGSL panel {pname}: fewer than 3 vertices")
        ejs = pj.get("edges") or [{} for _ in range(len(V))]
        edges, eps = [], []
        for i, ej in enumerate(ejs):
            a, b = ej.get("endpoints", [i, (i + 1) % len(V)])
            a, b = int(a), int(b)
            S, E = V[a], V[b]
            typ = ej.get("type", "curve" if ej.get("samples") else ("quadratic" if ej.get("params") else "line"))
            prm = ej.get("params", [])
            if typ == "line":
                e = Line(S, E)
            elif typ == "quadratic":
                e = QuadBezier(S, _rel(S, E, prm[0]), E)
            elif typ == "cubic":
                e = CubicBezier(S, _rel(S, E, prm[0]), _rel(S, E, prm[1]), E)
            elif typ in ("arc", "circle"):
                e = Arc(S, E, float(prm[0]) * float(np.linalg.norm(E - S)), bool(prm[1]),
                        "right" if bool(prm[2]) else "left")
            elif typ == "curve":
                pts = np.vstack([S] + [_rel(S, E, uv) for uv in ej.get("samples", [])] + [E])
                if len(pts) == 2:
                    e = Line(S, E)
                else:
                    e, err = fit_cubic(pts)
                    fit_errors[f"{pname}:{i}"] = round(err, 4)
            else:
                raise FormatError(f"PatternGSL panel {pname} edge {i}: unknown type {typ!r}")
            edges.append(e)
            eps.append((a, b))
        placement = {}
        if "translation" in pj:
            placement = {"translation": [float(x) * tr_f for x in pj["translation"]],
                         "rotation": [float(x) for x in pj.get("rotation", [0, 0, 0])]}
        roles = [ej.get("role", "unknown") for ej in pj.get("edges", [])] or None
        panels[pname] = Panel(pname, V, eps, edges, placement, roles=roles or [], label=str(pj.get("label", "")))
        names.append(pname)
    stitches: List[Stitch] = []
    for sj in d.get("stitches", []):
        flip, flip_src = True, "default"
        if isinstance(sj, dict):
            a, b = sj["a"], sj["b"]
            if "flip" in sj:
                flip, flip_src = bool(sj["flip"]), "declared"
            typ = sj.get("type", "unknown")
        else:
            if len(sj) == 4:
                a, b = sj[:2], sj[2:]
            else:
                a, b = sj[0], sj[1]
            typ = "unknown"
        ra = (names[int(a[0])] if not isinstance(a[0], str) else a[0], int(a[1]))
        rb = (names[int(b[0])] if not isinstance(b[0], str) else b[0], int(b[1]))
        stitches.append(Stitch(ra, rb, flip=flip, type=typ, intent_source="declared" if typ != "unknown" else "none",
                               flip_source=flip_src))
    pat = Pattern(name or d.get("name", "patterngsl"), panels, stitches, "mm",
                  {"source": "patterngsl", "patterngsl_meta": meta, "curve_fit_error_mm": fit_errors})
    if any(s.flip_source == "default" for s in stitches) and all(p.placement for p in panels.values()):
        derive_flips_from_placement(pat)
        # declared flips win over placement-derived ones
        for s, sj in zip(pat.stitches, d.get("stitches", [])):
            if isinstance(sj, dict) and "flip" in sj:
                s.flip, s.flip_source = bool(sj["flip"]), "declared"
    return pat


def pattern_to_patterngsl(pattern: Pattern, scale: float = 0.01, units: str = "cm", num_samples: int = 8,
                          curves_as_samples: bool = False) -> Dict[str, Any]:
    """Inverse converter (used for tests and for feeding PatternGSL-trained baselines).

    Lines carry no samples; quadratic/cubic edges carry relative control points (exact round trip) unless
    `curves_as_samples` is set, in which case they carry `num_samples` edge-relative points (lossy, fitted
    back with :func:`fit_cubic`). Arcs carry [radius / chord, large_arc, right]."""
    unit_mm = _UNIT_MM[units]
    f = scale / unit_mm   # mm -> normalised
    names = list(pattern.panels)
    panels = []
    for pname in names:
        p = pattern.panels[pname]
        edges = []
        for e, (a, b), role in zip(p.edges, p.endpoints, p.roles):
            S, E = e.start, e.end
            ej: Dict[str, Any] = {"endpoints": [int(a), int(b)], "role": role}
            if e.kind == "line":
                ej["type"] = "line"
            elif curves_as_samples and e.kind in ("quadratic", "cubic", "arc"):
                ts = np.linspace(0, 1, num_samples + 2)[1:-1]
                ej["type"] = "curve"
                ej["samples"] = [_abs_to_rel(S, E, np.asarray(e.point(float(t)))) for t in ts]
            elif e.kind == "quadratic":
                ej["type"] = "quadratic"
                ej["params"] = [_abs_to_rel(S, E, e.pts[1])]
            elif e.kind == "cubic":
                ej["type"] = "cubic"
                ej["params"] = [_abs_to_rel(S, E, e.pts[1]), _abs_to_rel(S, E, e.pts[2])]
            elif e.kind == "arc":
                ej["type"] = "arc"
                ej["params"] = [e.radius / max(e.chord(), 1e-9), bool(e.large_arc), e.center_side == "right"]
            edges.append(ej)
        pj: Dict[str, Any] = {"name": pname, "vertices": (p.vertices * f).tolist(), "edges": edges}
        if p.placement.get("translation") is not None:
            pj["translation"] = [float(x) / unit_mm for x in p.placement["translation"]]
            pj["rotation"] = list(p.placement.get("rotation", [0, 0, 0]))
        panels.append(pj)
    stitches = [{"a": [names.index(s.a[0]), int(s.a[1])], "b": [names.index(s.b[0]), int(s.b[1])],
                 "flip": bool(s.flip), "type": s.type} for s in pattern.stitches]
    return {"format": "patterngsl", "meta": {"scale": scale, "units": units, "num_panels": len(panels),
                                             "num_samples": num_samples},
            "name": pattern.name, "panels": panels, "stitches": stitches}


# =============================================================================================
# DXF (ASTM D6673 / AAMA-292)
# =============================================================================================
def _dxf_pairs(text: str):
    lines = text.splitlines()
    for i in range(0, len(lines) - 1, 2):
        try:
            code = int(lines[i].strip())
        except ValueError:
            continue
        yield code, lines[i + 1].strip()


def read_dxf_minimal(path: Union[str, Path]) -> Dict[str, Any]:
    """Tiny DXF reader: {'header': {var: value}, 'blocks': {name: {'polylines': [(layer, closed, (N,2))],
    'points': [(layer, (x, y))], 'texts': [(layer, (x, y), str)]}}, 'entities': same dict for the ENTITIES section}.
    Handles POLYLINE/VERTEX/SEQEND, LWPOLYLINE, POINT, TEXT/MTEXT, LINE (as 2-point open polyline)."""
    text = Path(path).read_text(errors="replace")
    out: Dict[str, Any] = {"header": {}, "blocks": {}, "entities": _new_block()}
    section: Optional[str] = None
    block: Optional[str] = None
    ent: Optional[Dict[str, Any]] = None
    poly: Optional[Dict[str, Any]] = None
    hvar: Optional[str] = None

    def target():
        return out["blocks"].setdefault(block, _new_block()) if block is not None else out["entities"]

    def flush():
        nonlocal ent, poly
        if ent is None:
            return
        t = ent["type"]
        if t == "VERTEX" and poly is not None:
            poly["pts"].append((float(ent.get(10, [0])[0]), float(ent.get(20, [0])[0])))
        elif t == "SEQEND" and poly is not None:
            target()["polylines"].append((poly["layer"], poly["closed"], np.asarray(poly["pts"], float)))
            poly = None
        elif t == "LWPOLYLINE":
            xs, ys = ent.get(10, []), ent.get(20, [])
            pts = np.asarray([(float(x), float(y)) for x, y in zip(xs, ys)], float)
            closed = bool(int(float(ent.get(70, ["0"])[0])) & 1)
            target()["polylines"].append((ent.get(8, ["0"])[0], closed, pts))
        elif t == "LINE":
            pts = np.asarray([(float(ent.get(10, [0])[0]), float(ent.get(20, [0])[0])),
                              (float(ent.get(11, [0])[0]), float(ent.get(21, [0])[0]))])
            target()["polylines"].append((ent.get(8, ["0"])[0], False, pts))
        elif t == "POINT":
            target()["points"].append((ent.get(8, ["0"])[0], (float(ent.get(10, [0])[0]), float(ent.get(20, [0])[0]))))
        elif t in ("TEXT", "MTEXT"):
            target()["texts"].append((ent.get(8, ["0"])[0], (float(ent.get(10, [0])[0]), float(ent.get(20, [0])[0])),
                                      ent.get(1, [""])[0]))
        ent = None

    for code, val in _dxf_pairs(text):
        if code == 0:
            flush()
            if val == "SECTION":
                section = "?"
            elif val == "ENDSEC":
                section = None
            elif val == "BLOCK":
                ent = {"type": "BLOCK"}
            elif val == "ENDBLK":
                block = None
            elif val == "POLYLINE":
                poly = {"layer": "0", "closed": False, "pts": []}
                ent = {"type": "POLYLINE"}
            else:
                ent = {"type": val}
            continue
        if section == "?" and code == 2:
            section = val
            continue
        if section == "HEADER":
            if code == 9:
                hvar = val
            elif hvar is not None:
                out["header"].setdefault(hvar, val)
            continue
        if ent is None:
            continue
        if ent["type"] == "BLOCK" and code == 2:
            block = val
            out["blocks"].setdefault(block, _new_block())
            continue
        if ent["type"] == "POLYLINE" and poly is not None:
            if code == 8:
                poly["layer"] = val
            elif code == 70:
                poly["closed"] = bool(int(float(val)) & 1)
            continue
        ent.setdefault(code, []).append(val)
    flush()
    return out


def _new_block() -> Dict[str, Any]:
    return {"polylines": [], "points": [], "texts": []}


def _split_runs(poly: np.ndarray, turn_idx: List[int]) -> List[np.ndarray]:
    n = len(poly)
    idx = sorted(set(int(i) % n for i in turn_idx))
    runs = []
    for k, i in enumerate(idx):
        j = idx[(k + 1) % len(idx)]
        if j <= i:
            run = np.vstack([poly[i:], poly[:j + 1]])
        else:
            run = poly[i:j + 1]
        runs.append(run)
    return runs


def _corner_indices(poly: np.ndarray, angle_deg: float = 12.0) -> List[int]:
    n = len(poly)
    out = []
    for i in range(n):
        a = poly[i] - poly[i - 1]
        b = poly[(i + 1) % n] - poly[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            continue
        c = float(np.clip(a @ b / (na * nb), -1, 1))
        if math.degrees(math.acos(c)) > angle_deg:
            out.append(i)
    return out


def _run_to_edges(run: np.ndarray, tol: float = 0.5) -> List[Any]:
    if len(run) == 2:
        return [Line(run[0], run[1])]
    S, E = run[0], run[-1]
    d = E - S
    L = np.linalg.norm(d)
    if L > 1e-9:
        dev = np.abs((run[:, 0] - S[0]) * d[1] - (run[:, 1] - S[1]) * d[0]) / L
        if dev.max() < 0.1:
            return [Line(S, E)]
    cur, err, over = fit_cubic(run, overshoot=True)
    seg_max = float(np.linalg.norm(np.diff(run, axis=0), axis=1).max())
    if (err <= tol and over <= max(tol, 0.1 * seg_max)) or len(run) < 5:
        return [cur]
    m = len(run) // 2
    return _run_to_edges(run[:m + 1], tol) + _run_to_edges(run[m:], tol)


def load_dxf(path: Union[str, Path], name: Optional[str] = None, boundary: str = "sew") -> Pattern:
    """ASTM/AAMA DXF -> Pattern. boundary='sew' prefers layer 14 sew lines (fallback layer 1 cut line)."""
    data = None
    reader = "minimal"
    try:  # agent C's reader (dict layout, docs/compile.md), converted to the tuple layout used below
        from ..compile import read_dxf as _compile_read_dxf  # type: ignore
        from ..compile.dxf import as_legacy_tuples  # type: ignore
        data, reader = as_legacy_tuples(_compile_read_dxf(path)), "sewable.compile.read_dxf"
    except ImportError:
        data = None
    if data is None:
        data = read_dxf_minimal(path)
    unit_mm = 1.0
    if not data.get("converted_to_mm", False):   # the minimal reader returns file units
        hdr = data.get("header", {})
        insunits = str(hdr.get("$INSUNITS", "")).strip()
        if insunits == "1":
            unit_mm = 25.4
        elif insunits == "5":
            unit_mm = 10.0
        texts_all = [t for b in data["blocks"].values() for t in b.get("texts", [])] + \
            list(data.get("entities", _new_block()).get("texts", []))
        for _, _, s_ in texts_all:
            if s_.replace(" ", "").upper().startswith("UNITS:ENGLISH"):
                unit_mm = 25.4
    blocks = {k: v for k, v in data["blocks"].items() if any(pl[0] in ("1", "14") for pl in v.get("polylines", []))}
    if not blocks and data.get("entities"):
        ents = data["entities"]
        k = 0
        for pl in ents["polylines"]:
            if pl[0] in ("1",) and len(pl[2]) >= 3:
                blocks[f"piece_{k}"] = {"polylines": [pl], "points": [], "texts": []}
                k += 1
    panels: Dict[str, Panel] = {}
    info: Dict[str, Any] = {}
    for bname, blk in blocks.items():
        pls = blk.get("polylines", [])
        cut = [pl for pl in pls if pl[0] == "1" and len(pl[2]) >= 3]
        sew = [pl for pl in pls if pl[0] == "14" and len(pl[2]) >= 3]
        chosen = sew if (boundary == "sew" and sew) else cut or sew
        src = "sew_line(14)" if chosen is sew else "cut_line(1)"
        if not chosen:
            continue
        poly = max(chosen, key=lambda pl: abs(signed_area(pl[2])))[2] * unit_mm
        if np.linalg.norm(poly[0] - poly[-1]) < 1e-6:
            poly = poly[:-1]
        keep = np.ones(len(poly), bool)
        keep[1:] = np.linalg.norm(np.diff(poly, axis=0), axis=1) > 1e-6
        poly = poly[keep]
        turns = []
        for layer, xy in blk.get("points", []):
            if layer == "2":
                dd = np.linalg.norm(poly - np.asarray(xy) * unit_mm, axis=1)
                if dd.min() < 0.5:
                    turns.append(int(np.argmin(dd)))
        if len(set(turns)) < 3:
            turns = sorted(set(turns) | set(_corner_indices(poly)))
        if len(set(turns)) < 3:
            turns = [0, len(poly) // 3, 2 * len(poly) // 3]
        runs = _split_runs(poly, turns)
        edges = []
        for r in runs:
            edges.extend(_run_to_edges(r))
        V = np.vstack([e.start for e in edges])
        nE = len(edges)
        eps = [(i, (i + 1) % nE) for i in range(nE)]
        for i, e in enumerate(edges):  # make loop exactly closed on shared vertices
            e.pts[0] = V[i].copy()
            e.pts[-1] = V[(i + 1) % nE].copy()
        pname = bname
        placement: Dict[str, Any] = {}
        for layer, _, s in blk.get("texts", []):
            ss = s.strip()
            if ss.lower().startswith("piece name:"):
                pname = ss.split(":", 1)[1].strip() or bname
            if layer == "15" and ss.lower().startswith("placement:"):
                vals = [float(v) for v in ss.split(":", 1)[1].split(",") if v.strip()]
                if len(vals) == 6:
                    placement = {"translation": vals[:3], "rotation": vals[3:]}
        panels[pname] = Panel(pname, V, eps, edges, placement, meta={"dxf_boundary": src, "dxf_block": bname})
        info[pname] = {"boundary": src, "n_points": int(len(poly)), "n_edges": nE}
    if not panels:
        raise FormatError(f"{path}: no closed layer-1/14 boundary found")
    return Pattern(name or Path(path).stem, panels, [], "mm",
                   {"source": "dxf", "dxf_reader": reader, "dxf_unit_mm": unit_mm, "dxf_pieces": info,
                    "stitches": "unknown"})
