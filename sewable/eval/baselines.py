"""Baseline converters: published generators' OUTPUT FILES -> ``sewable.core.Pattern`` (mm, CCW loops).

Every loader
  * reads one output file (or a directory holding one) of a published method,
  * converts to mm with CCW loops (CW loops are reversed and stitch references remapped),
  * takes stitch pairs from the method's own output and leaves their intent undeclared (``Stitch.type='unknown'``,
    ``intent_source='none'``, ``meta['label']='plain'``); :func:`baseline_graph` turns them into ``seam_equal``
    relations via ``seam_relations_from_stitches`` with provenance ``derived``. No intent is inferred from geometry
    (CONVENTIONS §3, docs/ARCHITECTURE.md "Generator-independent backbone"),
  * never invents missing information: absent fields are listed in ``pattern.meta['loader_report']['unknown']``,
    references that point nowhere are dropped and listed under ``dropped``; a pattern without panels raises
    ``FormatError``; a pattern without stitches is returned with ``policy='reject'`` (``strict=True`` raises),
  * isolates every format assumption in ONE dict per loader (``*_ASSUMPTIONS``) marked "VERIFY against released
    code"; nothing else in the loader hard-codes a format guess.

Supported layouts (details in each loader's docstring):
  aipparel    GCD-format ``*_specification.json`` (decoded output) or drawing-command token JSON
  sewformer   GCD-format ``*_specification.json`` or NeuralTailor tensors (.npz / .json: outlines, rotations,
              translations, stitch_tags, free_edges_mask)
  sewingldm   29-D edge vectors (.npz / .npy / .json), layout in ``SEWINGLDM_ASSUMPTIONS['layout']``
  chatgarment GarmentCode ``*_specification.json`` produced from the predicted JSON configuration
  garmentx    GarmentCode ``*_specification.json`` produced from the predicted parameter vector
  garmentgpt  GarmentCode-style ``*_specification.json`` produced by its pattern decoder
  patterngsl  PatternGSL JSON (meta / panels / stitches, σ-normalised coordinates)

Extra methods: ``register_baseline("name", loader)``; ``load_baseline("name", path)``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from sewable.core import (Arc, ConstraintGraph, CubicBezier, FormatError, Line, Panel, Pattern, QuadBezier, Stitch,
                          UnitError, derive_flips_from_placement, load_garmentcode, seam_relations_from_stitches)

__all__ = ["BASELINES", "register_baseline", "get_loader", "load_baseline", "baseline_graph", "load_with_graph",
           "load_aipparel", "load_sewformer", "load_sewingldm", "load_chatgarment", "load_garmentx",
           "load_garmentgpt", "load_patterngsl", "rel_to_abs", "abs_to_rel", "fit_cubic",
           "AIPPAREL_ASSUMPTIONS", "SEWFORMER_ASSUMPTIONS", "SEWINGLDM_ASSUMPTIONS", "GARMENTCODE_SPEC_ASSUMPTIONS",
           "PATTERNGSL_ASSUMPTIONS", "ALL_ASSUMPTIONS"]

PathLike = Union[str, Path]
from sewable.core.pattern import MAX_EXTENT_MM, MIN_EXTENT_MM   # CONVENTIONS §1 (D-018: 20-5000 mm)


# ==========================================================================================================
# FORMAT ASSUMPTIONS — one place per loader. Every entry: VERIFY against released code.
# ==========================================================================================================
GARMENTCODE_SPEC_ASSUMPTIONS: Dict[str, Any] = {
    # VERIFY against released code: ChatGarment (biansy000/ChatGarment), GarmentX, GarmentGPT and AIpparel write the
    # decoded pattern with pygarment's serialisation: <name>/<name>_specification.json (units_in_meter=100 -> cm,
    # relative curvature). We parse it with sewable.core.load_garmentcode (which owns the cm->mm and arc logic).
    "spec_glob": "*_specification.json",
    "parser": "sewable.core.load_garmentcode",
    "design_param_keys": ("design", "meta", "parameters"),   # a file with only these is a CONFIG, not a pattern
}

AIPPAREL_ASSUMPTIONS: Dict[str, Any] = {
    # VERIFY against released code (AIpparel-Code): token JSON emitted by our export of the decoded token stream.
    "format_tag": "aipparel-tokens",
    "units_to_mm": 10.0,                 # GCD-MM coordinates are cm
    "end_coords": "absolute",            # 'end' = edge end vertex in the panel frame, first vertex v_1 = (0, 0)
    "control_coords": "relative",        # control points in GarmentCode relative convention (along, perpendicular)
    "arc_params": "radius_rel,large_arc,right",   # like pygarment CircleEdge: radius relative to chord length
    "commands": {"<L>": "line", "<Q>": "quadratic", "<B>": "cubic", "<A>": "arc",
                 "<cL>": "line", "<cQ>": "quadratic", "<cB>": "cubic", "<cA>": "arc"},  # <c*> closes the loop
    "rotation": "euler_xyz_deg (3 values) or quaternion xyzw (4 values)",
    "stitch": "edges carrying the same tag token <tN> are stitched; >2 edges per tag are paired consecutively",
}

SEWFORMER_ASSUMPTIONS: Dict[str, Any] = {
    # VERIFY against released code (SewFormer / NeuralTailor NNSewingPattern): tensors already de-standardised.
    "units_to_mm": 10.0,                 # cm
    "keys": {"outlines": "outlines", "rotations": "rotations", "translations": "translations",
             "stitch_tags": "stitch_tags", "free_edges_mask": "free_edges_mask", "panel_names": "panel_names"},
    "edge_layout": "dx, dy, cx, cy",     # edge vector (end - start) + relative quadratic control; (0, 0) = straight
    "padding_eps": 1e-6,                 # an edge row with |row| < eps is padding; a panel with no edges is absent
    "rotation": "quaternion xyzw (scipy order)",
    "free_mask_true_means": "free",      # True = edge not stitched
    "tag_threshold": 1.0,                # mutual nearest stitch tags closer than this are paired
}

SEWINGLDM_ASSUMPTIONS: Dict[str, Any] = {
    # VERIFY against released code (SewingLDM): 29-D per-edge vector of the extended NeuralTailor representation
    # (sewingldm.md §3.1-3.2): 2 edge vec + 2 quad ctrl + 4 cubic ctrl + 4 circle (radius, angle, 2 flags)
    # + 2 type flags + 3 stitch tag + 1 stitch mask + 1 reversal + 3 attachment + 4 rotation + 3 translation = 29.
    "units_to_mm": 10.0,
    "layout": {"edge_vec": (0, 2), "quad_ctrl": (2, 4), "cubic_ctrl": (4, 8), "circle": (8, 12),
               "type_flags": (12, 14), "stitch_tag": (14, 17), "stitch_mask": (17, 18), "reversal": (18, 19),
               "attachment": (19, 22), "rotation": (22, 26), "translation": (26, 29)},
    "dim": 29,
    "type_code": {0: "line", 1: "quadratic", 2: "cubic", 3: "arc"},   # 2*flag0 + flag1 after thresholding at 0.5
    "control_coords": "relative",
    "circle": "radius in file units (absolute), sweep angle (rad, ignored), large_arc flag, right flag",
    "stitch_mask_one_means": "stitched",
    "tag_threshold": 1.0,
    "rotation": "quaternion xyzw (repeated on every edge of the panel; the first edge's value is used)",
    "reversal_flag": "recorded in stitch.meta, not interpreted (flip derived from placement)",
    "padding_eps": 1e-6,
}

PATTERNGSL_ASSUMPTIONS: Dict[str, Any] = {
    # VERIFY against released code (PatternGSL): hierarchical JSON (meta, panels, stitches), Eq. 1 v_gsl = σ v_local.
    "scale_key": ("scale", "sigma", "scale_factor"),
    "units_in_meter_default": 100,       # v_local in cm (GarmentCodeData lineage)
    "translation_normalised": False,     # only 2D local coordinates are σ-normalised
    "control_coords": "relative",        # 'curve parameters are expressed relative to each edge endpoint'
    "samples_coords": "relative",        # N_s boundary samples of a curved edge, relative to its endpoints
    "edge_types": {"line": "line", "straight": "line", "quadratic": "quadratic", "quad": "quadratic",
                   "cubic": "cubic", "arc": "arc", "circle": "arc", "curve": "curve"},
    "arc_params": "radius_rel,large_arc,right",
    "stitch_ref": "[panel_index_or_id, edge_index] or {'panel': ..., 'edge': ...}",
    "curve_fit": "least-squares cubic Bezier with fixed endpoints, chord-length parameters",
}

ALL_ASSUMPTIONS = {"garmentcode_spec": GARMENTCODE_SPEC_ASSUMPTIONS, "aipparel": AIPPAREL_ASSUMPTIONS,
                   "sewformer": SEWFORMER_ASSUMPTIONS, "sewingldm": SEWINGLDM_ASSUMPTIONS,
                   "patterngsl": PATTERNGSL_ASSUMPTIONS}


# ==========================================================================================================
# geometry helpers
# ==========================================================================================================
def _rot90(v: np.ndarray) -> np.ndarray:
    return np.array([-v[1], v[0]], dtype=float)


def rel_to_abs(S: np.ndarray, E: np.ndarray, rel: Sequence[float]) -> np.ndarray:
    """GarmentCode relative control coordinates -> absolute: S + u (E-S) + v rot90(E-S) (CONVENTIONS §2)."""
    d = np.asarray(E, float) - np.asarray(S, float)
    return np.asarray(S, float) + float(rel[0]) * d + float(rel[1]) * _rot90(d)


def abs_to_rel(S: np.ndarray, E: np.ndarray, c: np.ndarray) -> List[float]:
    """Inverse of :func:`rel_to_abs`."""
    d = np.asarray(E, float) - np.asarray(S, float)
    L2 = float(d @ d)
    if L2 < 1e-18:
        return [0.0, 0.0]
    w = np.asarray(c, float) - np.asarray(S, float)
    return [float(w @ d) / L2, float(w @ _rot90(d)) / L2]


def fit_cubic(S: np.ndarray, E: np.ndarray, pts: np.ndarray, iterations: int = 25) -> Tuple[np.ndarray, np.ndarray]:
    """Least-squares cubic Bézier control points (C1, C2) through interior samples, endpoints fixed.

    Chord-length parameters first, then ``iterations`` rounds of parameter correction (each sample re-projected
    onto the current fit, interior samples kept in order)."""
    S, E = np.asarray(S, float), np.asarray(E, float)
    P = np.vstack([S, np.asarray(pts, float).reshape(-1, 2), E])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    t = np.concatenate([[0.0], np.cumsum(seg)])
    t = t / t[-1] if t[-1] > 0 else np.linspace(0, 1, len(P))
    grid = np.linspace(0.0, 1.0, 1001)

    def solve(t):
        b1, b2 = 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2
        R = P - np.outer((1 - t) ** 3, S) - np.outer(t ** 3, E)
        sol, *_ = np.linalg.lstsq(np.column_stack([b1, b2]), R, rcond=None)
        return sol[0], sol[1]

    c1, c2 = solve(t)
    for _ in range(iterations):
        B = (np.outer((1 - grid) ** 3, S) + np.outer(3 * (1 - grid) ** 2 * grid, c1)
             + np.outer(3 * (1 - grid) * grid ** 2, c2) + np.outer(grid ** 3, E))
        idx = np.argmin(np.linalg.norm(P[1:-1, None, :] - B[None, :, :], axis=2), axis=1)
        tn = np.concatenate([[0.0], np.maximum.accumulate(grid[idx]), [1.0]])
        if np.allclose(tn, t, atol=1e-6):
            break
        t = tn
        c1, c2 = solve(t)
    return c1, c2


def _euler_from_quat(q: Sequence[float]) -> List[float]:
    import warnings
    from scipy.spatial.transform import Rotation
    q = np.asarray(q, float)
    if np.linalg.norm(q) < 1e-9:
        return [0.0, 0.0, 0.0]
    with warnings.catch_warnings():  # gimbal lock (e.g. 90° about y) is harmless: the rotation is still exact
        warnings.simplefilter("ignore", UserWarning)
        return [float(x) for x in Rotation.from_quat(q / np.linalg.norm(q)).as_euler("xyz", degrees=True)]


def _rotation_deg(r: Any) -> List[float]:
    r = [float(x) for x in r]
    return _euler_from_quat(r) if len(r) == 4 else r[:3]


# ==========================================================================================================
# registry
# ==========================================================================================================
BASELINES: Dict[str, Callable[..., Pattern]] = {}


def register_baseline(name: str, loader: Callable[..., Pattern], overwrite: bool = False) -> None:
    """Register a loader ``loader(path, **kw) -> Pattern`` under ``name`` (lower-case)."""
    key = name.lower()
    if key in BASELINES and not overwrite:
        raise KeyError(f"baseline {name!r} already registered")
    BASELINES[key] = loader


def get_loader(name: str) -> Callable[..., Pattern]:
    key = name.lower()
    if key in ("gslm-lite", "ours", "pattern"):
        return lambda path, **kw: Pattern.load(path)
    if key in ("garmentcode", "gcd", "spec"):
        return _load_gc_spec_named("garmentcode")
    if key not in BASELINES:
        raise KeyError(f"unknown baseline {name!r}; registered: {sorted(BASELINES)}")
    return BASELINES[key]


def load_baseline(name: str, path: PathLike, **kw: Any) -> Pattern:
    return get_loader(name)(path, **kw)


def baseline_graph(pattern: Pattern) -> ConstraintGraph:
    """Seam relations for a baseline pattern: every stitch -> seam_equal (provenance 'derived'), no intent inferred."""
    g = seam_relations_from_stitches(pattern, default_type="seam_equal", provenance="derived")
    g.meta.update({"convention": "baseline stitches labelled plain (seam_equal), intent not declared by the method",
                   "source": pattern.meta.get("source", "baseline")})
    return g


def load_with_graph(name: str, path: PathLike, **kw: Any) -> Tuple[Pattern, ConstraintGraph]:
    p = load_baseline(name, path, **kw)
    return p, baseline_graph(p)


# ==========================================================================================================
# common builder
# ==========================================================================================================
def _new_report(fmt: str, assumptions: Mapping[str, Any]) -> Dict[str, Any]:
    return {"format": fmt, "assumptions_ref": fmt, "unknown": [], "dropped": [], "notes": [], "policy": "accept"}


def _mark_plain(p: Pattern) -> None:
    for s in p.stitches:
        s.type = "unknown"
        s.intent_source = "none"
        s.meta["label"] = "plain"


def _finish(p: Pattern, report: Dict[str, Any], source: str, path: Optional[PathLike], strict: bool) -> Pattern:
    _mark_plain(p)
    if not p.stitches:
        report["unknown"].append("stitches")
        report["policy"] = "reject"
        report["reason"] = "no stitches in the output (INTERFACES missing-information policy: reject)"
        if strict:
            raise FormatError(f"{source}: {report['reason']}")
    if any(not pan.placement for pan in p.panels.values()):
        report["unknown"].append("placement")
    if any(s.flip_source == "default" for s in p.stitches):
        report["notes"].append("flip defaulted to True for stitches without 3D placement (flip_source='default')")
    report["unknown"] = sorted(set(report["unknown"]))
    p.meta.update({"source": source, "loader_report": report})
    if path is not None:
        p.meta["source_file"] = str(path)
    return p


def _build_pattern(name: str, panels: List[Dict[str, Any]], stitches: List[Tuple[Tuple[str, int], Tuple[str, int], Dict[str, Any]]],
                   report: Dict[str, Any], strict: bool = False) -> Pattern:
    """panels: [{name, V (n,2) mm, edges: [{kind, i, j, ctrl: [abs], radius, large_arc, center_side}], placement, label, meta}]"""
    if not panels:
        raise FormatError(f"{name}: no panels")
    out: Dict[str, Panel] = {}
    remaps: Dict[str, Dict[int, int]] = {}
    for spec in panels:
        V = np.asarray(spec["V"], float)
        edges, eps = [], []
        for ed in spec["edges"]:
            i, j = int(ed["i"]), int(ed["j"])
            S, E = V[i], V[j]
            k = ed["kind"]
            if k == "line":
                e = Line(S, E)
            elif k == "quadratic":
                e = QuadBezier(S, ed["ctrl"][0], E)
            elif k == "cubic":
                e = CubicBezier(S, ed["ctrl"][0], ed["ctrl"][1], E)
            elif k == "arc":
                e = Arc(S, E, float(ed["radius"]), bool(ed.get("large_arc", False)), ed.get("center_side", "right"))
            else:
                raise FormatError(f"{name}/{spec['name']}: unknown edge kind {k}")
            edges.append(e)
            eps.append((i, j))
        pan = Panel(spec["name"], V, eps, edges, spec.get("placement") or {}, label=str(spec.get("label", "")),
                    meta=dict(spec.get("meta", {})))
        if not pan.is_loop():
            pan.meta["not_a_loop"] = True
            report["notes"].append(f"panel {pan.name} is not a closed loop")
        ext = max(pan.bbox()) if len(V) >= 2 else 0.0
        pan.meta["extent_mm"] = ext
        if not (MIN_EXTENT_MM <= ext <= MAX_EXTENT_MM):
            if strict:
                raise UnitError(f"{name}/{pan.name}: extent {ext:.1f} mm outside [{MIN_EXTENT_MM}, {MAX_EXTENT_MM}]")
            report.setdefault("extent_violations", []).append({"panel": pan.name, "extent_mm": ext})
        try:
            area = pan.area()
        except Exception:
            area = 0.0
        if area < 0:
            remaps[pan.name] = pan.reverse()
        out[pan.name] = pan
    # pattern-level unit sanity: catches x10 / x25.4 mistakes even in tolerant mode
    exts = [p.meta["extent_mm"] for p in out.values()]
    if max(exts) < MIN_EXTENT_MM or max(exts) > MAX_EXTENT_MM:
        raise UnitError(f"{name}: largest panel extent {max(exts):.1f} mm, units look wrong")
    sts: List[Stitch] = []
    for a, b, meta in stitches:
        refs = []
        ok = True
        for pn, ei in (a, b):
            pn, ei = str(pn), int(ei)
            if pn not in out or not (0 <= ei < out[pn].n_edges()):
                ok = False
                break
            if pn in remaps:
                ei = remaps[pn][ei]
            refs.append((pn, ei))
        if not ok:
            report["dropped"].append({"stitch": [list(map(str, a)), list(map(str, b))], "reason": "invalid reference"})
            continue
        st = Stitch(refs[0], refs[1], flip=True, flip_source="default", meta=dict(meta))
        if "flip" in meta:
            st.flip, st.flip_source = bool(meta["flip"]), "declared"
            if (refs[0][0] in remaps) != (refs[1][0] in remaps):
                st.flip = not st.flip
        sts.append(st)
    p = Pattern(name, out, sts, "mm", {})
    derive_flips_from_placement(p)
    if remaps:
        report["notes"].append(f"reversed CW panels: {sorted(remaps)}")
    return p


def _pair_by_tags(edges: List[Tuple[str, int, np.ndarray]], threshold: float) -> Tuple[List[Tuple[Tuple[str, int], Tuple[str, int]]], List]:
    """Greedy mutual-nearest pairing of stitch tags (NeuralTailor style). Returns (pairs, unpaired refs)."""
    if len(edges) < 2:
        return [], [(p, e) for p, e, _ in edges]
    T = np.vstack([t for _, _, t in edges])
    D = np.linalg.norm(T[:, None, :] - T[None, :, :], axis=2)
    np.fill_diagonal(D, np.inf)
    used = np.zeros(len(edges), bool)
    pairs = []
    for flat in np.argsort(D, axis=None):
        i, j = divmod(int(flat), len(edges))
        if D[i, j] > threshold:
            break
        if used[i] or used[j] or i == j:
            continue
        used[i] = used[j] = True
        pairs.append(((edges[i][0], edges[i][1]), (edges[j][0], edges[j][1])))
    return pairs, [(edges[k][0], edges[k][1]) for k in range(len(edges)) if not used[k]]


def _read_any(path: PathLike) -> Dict[str, Any]:
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    if path.suffix == ".npy":
        return {"edges": np.load(path, allow_pickle=False)}
    return json.loads(path.read_text())


# ==========================================================================================================
# GarmentCode specification (ChatGarment, GarmentX, GarmentGPT, AIpparel/SewFormer decoded output)
# ==========================================================================================================
def _find_spec(path: PathLike, which: Optional[str] = None) -> Path:
    path = Path(path)
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(path)
    cands = sorted(path.rglob(GARMENTCODE_SPEC_ASSUMPTIONS["spec_glob"]))
    if which is not None:
        cands = [c for c in cands if which in c.name]
    if not cands:
        raise FormatError(f"{path}: no {GARMENTCODE_SPEC_ASSUMPTIONS['spec_glob']} found (decode the predicted "
                          "configuration with GarmentCode first)")
    if len(cands) > 1:
        raise FormatError(f"{path}: several specification files {[c.name for c in cands[:5]]}; pass which=...")
    return cands[0]


def _is_gc_spec(d: Mapping[str, Any]) -> bool:
    pat = d.get("pattern", d)
    return isinstance(pat, Mapping) and isinstance(pat.get("panels"), Mapping)


def _load_gc_spec(path: PathLike, source: str, which: Optional[str] = None, strict: bool = False,
                  data: Optional[Mapping[str, Any]] = None) -> Pattern:
    report = _new_report("garmentcode_spec", GARMENTCODE_SPEC_ASSUMPTIONS)
    if data is None:
        f = _find_spec(path, which)
        data = json.loads(f.read_text())
        path = f
    if not _is_gc_spec(data):
        if any(k in data for k in GARMENTCODE_SPEC_ASSUMPTIONS["design_param_keys"]):
            raise FormatError(f"{path}: looks like a design configuration, not a pattern; run GarmentCode to "
                              "produce *_specification.json")
        raise FormatError(f"{path}: not a GarmentCode specification")
    pat = data.get("pattern", data)
    if not pat.get("panels"):
        raise FormatError(f"{path}: no panels")
    if "stitches" not in pat:
        report["unknown"].append("stitches")
    n_raw = len(pat.get("stitches", []))
    p = load_garmentcode(dict(data), name=Path(path).stem.replace("_specification", "") if path else None)
    # drop references that point nowhere (load_garmentcode keeps them; metrics and seam checks need valid refs)
    keep = []
    for s in p.stitches:
        ok = all(r[0] in p.panels and 0 <= r[1] < p.panels[r[0]].n_edges() for r in (s.a, s.b))
        (keep if ok else report["dropped"]).append(s if ok else {"stitch": [list(s.a), list(s.b)], "reason": "invalid reference"})
    p.stitches = keep
    if len(p.stitches) + len(report["dropped"]) < n_raw:
        report["dropped"].append({"n_malformed": n_raw - len(p.stitches) - len(report["dropped"]),
                                  "reason": "stitch entries without exactly two sides"})
    return _finish(p, report, source, path, strict)


def _load_gc_spec_named(source: str) -> Callable[..., Pattern]:
    def f(path: PathLike, which: Optional[str] = None, strict: bool = False) -> Pattern:
        return _load_gc_spec(path, source, which, strict)
    return f


def load_chatgarment(path: PathLike, which: Optional[str] = None, strict: bool = False) -> Pattern:
    """ChatGarment output. Expected layout: the predicted GarmentCode JSON configuration decoded by GarmentCode into
    ``<out>/<name>/<name>_specification.json`` (pass the file or a directory holding exactly one, else ``which``).
    The configuration alone (``design`` dict) is rejected with an explanation. Units cm -> mm via load_garmentcode."""
    return _load_gc_spec(path, "chatgarment", which, strict)


def load_garmentx(path: PathLike, which: Optional[str] = None, strict: bool = False) -> Pattern:
    """GarmentX output. Expected layout: the predicted parameter vector decoded by GarmentCode into
    ``<name>_specification.json`` (same handling as :func:`load_chatgarment`)."""
    return _load_gc_spec(path, "garmentx", which, strict)


def load_garmentgpt(path: PathLike, which: Optional[str] = None, strict: bool = False) -> Pattern:
    """GarmentGPT output after its RVQ decoder, serialised as a GarmentCode-style ``*_specification.json``."""
    return _load_gc_spec(path, "garmentgpt", which, strict)


# ==========================================================================================================
# AIpparel
# ==========================================================================================================
def load_aipparel(path: PathLike, which: Optional[str] = None, strict: bool = False) -> Pattern:
    """AIpparel output.

    Layout A (decoded): GCD-format ``*_specification.json`` (pattern.panels dict, stitches list) -> GarmentCode parser.
    Layout B (tokens): JSON ``{"format": "aipparel-tokens", "panels": [{"name", "rotation", "translation",
    "edges": [{"cmd": "<L>|<Q>|<B>|<A>|<cL>|<cQ>|<cB>|<cA>", "end": [x, y], "params": [...], "tag": "<tN>"|null}]}]}``
    where ``end`` is the regressed end vertex (absent for closing commands), ``params`` the regressed control points
    (relative) or arc parameters, and ``tag`` the stitch tag token. Assumptions: :data:`AIPPAREL_ASSUMPTIONS`."""
    pth = Path(path)
    d = json.loads(_find_spec(pth, which).read_text()) if pth.is_dir() else json.loads(pth.read_text())
    if _is_gc_spec(d):
        return _load_gc_spec(path, "aipparel", which, strict, data=d)
    A = AIPPAREL_ASSUMPTIONS
    if d.get("format") != A["format_tag"] and not (isinstance(d.get("panels"), list) and d["panels"] and "edges" in d["panels"][0]):
        raise FormatError(f"{path}: neither a GCD specification nor AIpparel token JSON")
    report = _new_report("aipparel_tokens", A)
    sc = float(d.get("units_to_mm", A["units_to_mm"]))
    panels, tagged = [], {}
    for pi, pj in enumerate(d.get("panels", [])):
        name = str(pj.get("name") or f"panel_{pi}")
        start = np.asarray(pj.get("start", [0.0, 0.0]), float) * sc
        V = [start]
        edges = []
        cmds = pj.get("edges", [])
        for k, ej in enumerate(cmds):
            cmd = ej.get("cmd", "<L>")
            kind = A["commands"].get(cmd)
            if kind is None:
                raise FormatError(f"{path}/{name}: unknown command {cmd}")
            closing = cmd.startswith("<c") or k == len(cmds) - 1 and "end" not in ej
            i = len(V) - 1
            if closing:
                j = 0
            else:
                if "end" not in ej:
                    report["unknown"].append(f"{name}.edge{k}.end")
                    raise FormatError(f"{path}/{name}: edge {k} has no end vertex")
                V.append(np.asarray(ej["end"], float) * sc)
                j = len(V) - 1
            edges.append({"kind": kind, "i": i, "j": j, "params": ej.get("params"), "tag": ej.get("tag")})
            if closing:
                break
        if edges and edges[-1]["j"] != 0:   # no explicit closing command: close with a line
            report["notes"].append(f"{name}: loop closed with an implicit line")
            edges.append({"kind": "line", "i": len(V) - 1, "j": 0, "params": None, "tag": None})
        Varr = np.vstack(V)
        for k, ed in enumerate(edges):
            S, E = Varr[ed["i"]], Varr[ed["j"]]
            prm = ed.pop("params")
            if ed["kind"] in ("quadratic", "cubic"):
                need = 1 if ed["kind"] == "quadratic" else 2
                if not prm or len(prm) < need:
                    report["unknown"].append(f"{name}.edge{k}.params")
                    ed["kind"] = "line"
                else:
                    ed["ctrl"] = [rel_to_abs(S, E, c) for c in prm[:need]]
            elif ed["kind"] == "arc":
                if not prm:
                    report["unknown"].append(f"{name}.edge{k}.params")
                    ed["kind"] = "line"
                else:
                    ed["radius"] = float(prm[0]) * float(np.linalg.norm(E - S))
                    ed["large_arc"] = bool(prm[1]) if len(prm) > 1 else False
                    ed["center_side"] = "right" if (len(prm) > 2 and bool(prm[2])) else "left"
            if ed.get("tag"):
                tagged.setdefault(str(ed["tag"]), []).append((name, k))
        placement = {}
        if "translation" in pj:
            placement = {"translation": [float(x) * sc for x in pj["translation"]],
                         "rotation": _rotation_deg(pj.get("rotation", [0, 0, 0]))}
        panels.append({"name": name, "V": Varr, "edges": edges, "placement": placement})
    stitches = []
    for tag, refs in tagged.items():
        if len(refs) == 1:
            report["dropped"].append({"tag": tag, "reason": "tag on a single edge"})
            continue
        if len(refs) > 2:
            report["notes"].append(f"tag {tag} on {len(refs)} edges, paired consecutively")
        for a, b in zip(refs[0::2], refs[1::2]):
            stitches.append((a, b, {"tag": tag}))
    p = _build_pattern(str(d.get("name", pth.stem)), panels, stitches, report, strict)
    return _finish(p, report, "aipparel", path, strict)


# ==========================================================================================================
# SewFormer / NeuralTailor tensors
# ==========================================================================================================
def _decode_loop(name: str, rows: np.ndarray, sc: float, kinds: List[str], ctrl_rel: List[List[Sequence[float]]],
                 arc: List[Optional[Tuple[float, bool, bool]]], report: Dict[str, Any]) -> Dict[str, Any]:
    """Edge vectors (n,2) in file units -> vertex loop starting at the origin; last edge closes the loop."""
    vec = rows * sc
    n = len(vec)
    V = np.vstack([np.zeros(2), np.cumsum(vec[:-1], axis=0)])
    gap = float(np.linalg.norm(vec.sum(axis=0)))
    if gap > 1.0:
        report["notes"].append(f"{name}: edge vectors do not close (gap {gap:.2f} mm); last edge snapped to start")
    edges = []
    for k in range(n):
        i, j = k, (k + 1) % n
        ed: Dict[str, Any] = {"kind": kinds[k], "i": i, "j": j}
        if kinds[k] in ("quadratic", "cubic"):
            ed["ctrl"] = [rel_to_abs(V[i], V[j], c) for c in ctrl_rel[k]]
        elif kinds[k] == "arc":
            r, la, right = arc[k]  # type: ignore[misc]
            ed.update({"radius": r * sc, "large_arc": la, "center_side": "right" if right else "left"})
        edges.append(ed)
    return {"V": V, "edges": edges, "closure_gap_mm": gap}


def load_sewformer(path: PathLike, which: Optional[str] = None, strict: bool = False) -> Pattern:
    """SewFormer (and NeuralTailor-format) output.

    Layout A: GCD-format ``*_specification.json`` (SewFormer's serialised prediction) -> GarmentCode parser.
    Layout B: tensors in ``.npz`` or ``.json`` with ``outlines`` (N_p, N_e, 4) = (dx, dy, cx, cy) per edge,
    ``rotations`` (N_p, 4) quaternion, ``translations`` (N_p, 3), ``stitch_tags`` (N_p, N_e, 3),
    ``free_edges_mask`` (N_p, N_e) and optional ``panel_names``. Stitches are recovered by mutual-nearest pairing of
    the tags of non-free edges. Assumptions: :data:`SEWFORMER_ASSUMPTIONS`."""
    pth = Path(path)
    if pth.is_dir() or pth.suffix == ".json":
        d = json.loads(_find_spec(pth, which).read_text()) if pth.is_dir() else json.loads(pth.read_text())
        if _is_gc_spec(d):
            return _load_gc_spec(path, "sewformer", which, strict, data=d)
    else:
        d = _read_any(pth)
    A = SEWFORMER_ASSUMPTIONS
    K = A["keys"]
    if K["outlines"] not in d:
        raise FormatError(f"{path}: no '{K['outlines']}' tensor")
    report = _new_report("neuraltailor_tensors", A)
    sc = float(A["units_to_mm"])
    O = np.asarray(d[K["outlines"]], float)
    if O.ndim != 3 or O.shape[2] < 2:
        raise FormatError(f"{path}: outlines must be (N_p, N_e, 4)")
    Np, Ne = O.shape[:2]
    R = np.asarray(d[K["rotations"]], float) if K["rotations"] in d else None
    Tr = np.asarray(d[K["translations"]], float) if K["translations"] in d else None
    tags = np.asarray(d[K["stitch_tags"]], float) if K["stitch_tags"] in d else None
    free = np.asarray(d[K["free_edges_mask"]], float) > 0.5 if K["free_edges_mask"] in d else None
    names = [str(x) for x in d[K["panel_names"]]] if K["panel_names"] in d else [f"panel_{i}" for i in range(Np)]
    for k, v in (("rotations", R), ("translations", Tr), ("stitch_tags", tags), ("free_edges_mask", free)):
        if v is None:
            report["unknown"].append(k)
    panels, stitched = [], []
    for pi in range(Np):
        valid = [k for k in range(Ne) if np.linalg.norm(O[pi, k]) > A["padding_eps"]]
        if len(valid) < 3:
            continue
        rows = O[pi, valid, :2]
        curv = O[pi, valid, 2:4] if O.shape[2] >= 4 else np.zeros((len(valid), 2))
        kinds = ["line" if np.linalg.norm(c) < A["padding_eps"] else "quadratic" for c in curv]
        dec = _decode_loop(names[pi], rows, sc, kinds, [[c] for c in curv], [None] * len(valid), report)
        placement = {}
        if Tr is not None:
            placement = {"translation": (Tr[pi] * sc).tolist(),
                         "rotation": _rotation_deg(R[pi]) if R is not None else [0.0, 0.0, 0.0]}
        panels.append({"name": names[pi], "V": dec["V"], "edges": dec["edges"], "placement": placement,
                       "meta": {"closure_gap_mm": dec["closure_gap_mm"], "source_rows": valid}})
        if tags is not None:
            for local, k in enumerate(valid):
                is_free = bool(free[pi, k]) if free is not None else False
                if not is_free:
                    stitched.append((names[pi], local, tags[pi, k]))
    pairs, unpaired = _pair_by_tags(stitched, float(A["tag_threshold"]))
    if unpaired:
        report["dropped"].append({"unpaired_stitched_edges": [list(map(str, u)) for u in unpaired],
                                  "reason": "no tag partner within threshold"})
    p = _build_pattern(str(d.get("name", pth.stem)) if isinstance(d, dict) else pth.stem, panels,
                       [(a, b, {}) for a, b in pairs], report, strict)
    return _finish(p, report, "sewformer", path, strict)


# ==========================================================================================================
# SewingLDM (29-D edge vectors)
# ==========================================================================================================
def load_sewingldm(path: PathLike, n_edges_max: Optional[int] = None, strict: bool = False) -> Pattern:
    """SewingLDM output: decoded 29-D edge vectors.

    Layout: ``.npz``/``.json`` with ``edges`` of shape (N_p, N_i, 29) or (N_p * N_i, 29) (then ``n_edges_max`` /
    key ``n_edges_max`` gives N_i), optional ``panel_names``; or a bare ``.npy`` array. Per-edge columns follow
    ``SEWINGLDM_ASSUMPTIONS['layout']``; all-zero rows are padding; type from two flags; stitches by mutual-nearest
    tag pairing among edges whose stitch mask is set. The reversal flag is stored, not interpreted."""
    pth = Path(path)
    d = _read_any(pth)
    A = SEWINGLDM_ASSUMPTIONS
    L = A["layout"]
    if "edges" not in d:
        raise FormatError(f"{path}: no 'edges' array")
    X = np.asarray(d["edges"], float)
    if X.shape[-1] != A["dim"]:
        raise FormatError(f"{path}: expected {A['dim']}-D edge vectors, got {X.shape[-1]}")
    if X.ndim == 2:
        ni = int(n_edges_max or d.get("n_edges_max", 0) or 0)
        if ni <= 0 or X.shape[0] % ni:
            raise FormatError(f"{path}: flat (N, 29) array needs n_edges_max dividing N")
        X = X.reshape(-1, ni, A["dim"])
    report = _new_report("sewingldm_29d", A)
    sc = float(A["units_to_mm"])
    Np, Ne, _ = X.shape
    names = [str(x) for x in d["panel_names"]] if "panel_names" in d else [f"panel_{i}" for i in range(Np)]

    def col(row, key):
        a, b = L[key]
        return row[a:b]

    panels, stitched = [], []
    for pi in range(Np):
        valid = [k for k in range(Ne) if np.linalg.norm(X[pi, k]) > A["padding_eps"]]
        if len(valid) < 3:
            continue
        kinds, ctrls, arcs, attach = [], [], [], []
        for k in valid:
            r = X[pi, k]
            fl = (col(r, "type_flags") > 0.5).astype(int)
            kind = A["type_code"][int(2 * fl[0] + fl[1])]
            kinds.append(kind)
            if kind == "quadratic":
                ctrls.append([col(r, "quad_ctrl")])
            elif kind == "cubic":
                c = col(r, "cubic_ctrl")
                ctrls.append([c[:2], c[2:]])
            else:
                ctrls.append([])
            circ = col(r, "circle")
            arcs.append((float(circ[0]), bool(circ[2] > 0.5), bool(circ[3] > 0.5)) if kind == "arc" else None)
            attach.append((col(r, "attachment") > 0.5).astype(int).tolist())
        rows = X[pi, valid][:, L["edge_vec"][0]:L["edge_vec"][1]]
        dec = _decode_loop(names[pi], rows, sc, kinds, ctrls, arcs, report)
        r0 = X[pi, valid[0]]
        placement = {"translation": (col(r0, "translation") * sc).tolist(), "rotation": _rotation_deg(col(r0, "rotation"))}
        panels.append({"name": names[pi], "V": dec["V"], "edges": dec["edges"], "placement": placement,
                       "meta": {"closure_gap_mm": dec["closure_gap_mm"], "attachment_flags": attach}})
        for local, k in enumerate(valid):
            r = X[pi, k]
            if float(col(r, "stitch_mask")[0]) > 0.5:
                stitched.append((names[pi], local, col(r, "stitch_tag")))
    rev = {}
    for pi in range(Np):
        valid = [k for k in range(Ne) if np.linalg.norm(X[pi, k]) > A["padding_eps"]]
        for local, k in enumerate(valid):
            rev[(names[pi], local)] = float(X[pi, k, L["reversal"][0]])
    pairs, unpaired = _pair_by_tags(stitched, float(A["tag_threshold"]))
    if unpaired:
        report["dropped"].append({"unpaired_stitched_edges": [list(map(str, u)) for u in unpaired],
                                  "reason": "no tag partner within threshold"})
    st = [(a, b, {"reversal_flag": [rev.get(a, 0.0), rev.get(b, 0.0)]}) for a, b in pairs]
    p = _build_pattern(pth.stem, panels, st, report, strict)
    return _finish(p, report, "sewingldm", path, strict)


# ==========================================================================================================
# PatternGSL
# ==========================================================================================================
def load_patterngsl(path: PathLike, strict: bool = False) -> Pattern:
    """PatternGSL output JSON.

    Layout: ``{"meta": {"scale": σ, "num_panels", "num_samples", "units_in_meter"?}, "panels": [{"id"|"name",
    "vertices": [[x, y], ...] (σ-normalised), "edges": [{"type": "line|quadratic|cubic|arc|curve",
    "endpoints"?: [i, j], "params"?: [...relative...], "samples"?: [[u, v], ...]}], "translation"?, "rotation"?}],
    "stitches": [[[panel, edge], [panel, edge]], ...]}``. Straight edges carry no samples; a curved edge given only by
    samples is fitted with a cubic Bézier (endpoints fixed). Assumptions: :data:`PATTERNGSL_ASSUMPTIONS`."""
    pth = Path(path)
    d = json.loads(pth.read_text())
    A = PATTERNGSL_ASSUMPTIONS
    if not isinstance(d.get("panels"), list):
        raise FormatError(f"{path}: PatternGSL JSON needs a 'panels' array")
    report = _new_report("patterngsl", A)
    meta = d.get("meta", {}) or {}
    sigma = next((float(meta[k]) for k in A["scale_key"] if k in meta), None)
    if sigma is None:
        report["unknown"].append("meta.scale")
        sigma = 1.0
    uim = float(meta.get("units_in_meter", A["units_in_meter_default"]))
    if "units_in_meter" not in meta:
        report["notes"].append(f"units_in_meter assumed {A['units_in_meter_default']}")
    sc = 1000.0 / uim                              # file units -> mm
    panels, index_to_name = [], {}
    for pi, pj in enumerate(d["panels"]):
        name = str(pj.get("id", pj.get("name", f"panel_{pi}")))
        index_to_name[pi] = name
        V = np.asarray(pj.get("vertices", []), float) / sigma * sc
        if V.ndim != 2 or len(V) < 3:
            report["dropped"].append({"panel": name, "reason": "fewer than 3 vertices"})
            continue
        n = len(V)
        edges = []
        ej_list = pj.get("edges") or [{"type": "line"} for _ in range(n)]
        for k, ej in enumerate(ej_list):
            i, j = (int(ej["endpoints"][0]), int(ej["endpoints"][1])) if "endpoints" in ej else (k % n, (k + 1) % n)
            S, E = V[i], V[j]
            t = A["edge_types"].get(str(ej.get("type", "line")).lower())
            if t is None:
                raise FormatError(f"{path}/{name}: unknown edge type {ej.get('type')}")
            prm, smp = ej.get("params"), ej.get("samples")
            ed: Dict[str, Any] = {"kind": t, "i": i, "j": j}
            if t == "quadratic" and prm:
                ed["ctrl"] = [rel_to_abs(S, E, prm[0])]
            elif t == "cubic" and prm and len(prm) >= 2:
                ed["ctrl"] = [rel_to_abs(S, E, prm[0]), rel_to_abs(S, E, prm[1])]
            elif t == "arc" and prm:
                ed.update({"radius": float(prm[0]) * float(np.linalg.norm(E - S)),
                           "large_arc": bool(prm[1]) if len(prm) > 1 else False,
                           "center_side": "right" if (len(prm) > 2 and bool(prm[2])) else "left"})
            elif t in ("quadratic", "cubic", "curve") and smp:
                pts = np.vstack([rel_to_abs(S, E, s) for s in smp])
                c1, c2 = fit_cubic(S, E, pts)
                ed.update({"kind": "cubic", "ctrl": [c1, c2]})
                report["notes"].append(f"{name}.edge{k}: cubic fitted to {len(smp)} samples")
            elif t != "line":
                report["unknown"].append(f"{name}.edge{k}.params")
                ed["kind"] = "line"
            edges.append(ed)
        placement = {}
        if "translation" in pj:
            tr = np.asarray(pj["translation"], float)
            if A["translation_normalised"]:
                tr = tr / sigma
            placement = {"translation": (tr * sc).tolist(), "rotation": _rotation_deg(pj.get("rotation", [0, 0, 0]))}
        panels.append({"name": name, "V": V, "edges": edges, "placement": placement})
    stitches = []
    for sj in d.get("stitches", []) or []:
        sides = []
        for side in sj:
            if isinstance(side, Mapping):
                pn, ei = side.get("panel"), side.get("edge")
            else:
                pn, ei = side[0], side[1]
            if isinstance(pn, (int, np.integer)) and not isinstance(pn, bool):
                pn = index_to_name.get(int(pn), f"#{pn}")
            sides.append((str(pn), int(ei)))
        if len(sides) != 2:
            report["dropped"].append({"stitch": sj, "reason": "not two sides"})
            continue
        stitches.append((sides[0], sides[1], {}))
    if "stitches" not in d:
        report["unknown"].append("stitches")
    p = _build_pattern(str(d.get("name", pth.stem)), panels, stitches, report, strict)
    return _finish(p, report, "patterngsl", path, strict)


for _n, _f in (("aipparel", load_aipparel), ("sewformer", load_sewformer), ("sewingldm", load_sewingldm),
               ("chatgarment", load_chatgarment), ("garmentx", load_garmentx), ("garmentgpt", load_garmentgpt),
               ("patterngsl", load_patterngsl)):
    register_baseline(_n, _f)
