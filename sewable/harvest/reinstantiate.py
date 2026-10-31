"""Re-instantiate GarmentCodeData designs with hooks installed, or fall back to stitch-derived relations.

    harvest_design(design_params, body, *, pygarment=None) -> (Pattern, ConstraintGraph)
    harvest_garment_dir(gdir, backend) -> record dict (pattern, graph, consistency, ids, mode)
    harvest_directory(spec_dir, out_dir, workers=1, *, pygarment='auto') -> summary dict

GarmentCodeData v2 layout (walked recursively; any folder holding a `*_specification.json` is a garment):
    <root>/garments_5000_<k>/{default_body,random_body}/<design_id>/
        <design_id>_specification.json      pattern spec (cm)
        <design_id>_design_params.yaml      {'design': {...}}  GarmentCode design leaves {'v': ...}
        <design_id>_body_measurements.yaml  {'body': {...}}    (cm)
Backends: a pygarment module object, a FakePygarment instance, or the names 'auto' | 'pygarment' | 'fake' | 'none'.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.constraints import GATHER_MIN, ConstraintGraph, seam_relations_from_stitches
from ..check.seamline import seam_line_residual
from ..core.pattern import (EXTENT_TAIL_MIN_MM, Pattern, UnitError, batch_median_extent, is_extent_tail, load_garmentcode,
                            median_extent)
from . import HARVEST_VERSION
from .consistency import check_consistency
from .hooks import (PROGRAM_WARN_TOL_MM, TARGETS, HarvestRecorder, HarvestUnavailable, import_pygarment, install_hooks,
                    resolve_target, tree_ancestors, tree_panels,
                    track_design, uninstall_hooks)

SPEC_GLOB = "*_specification.json"
# D-011 edge-level separating test on the 200-garment pilot (stored geometry, 49 vertex-deviation vs 144 matched
# garments): seam_equal, dart and dimension agree (same median, p95 within 0.5 mm) but ease (p95 15.8 vs 0.4 mm) and
# gather (median 0.10 vs 0.00, p95 55.7 vs 8.8 mm) are worse, so the vertex-deviation garments stay quarantined.
# Mirror residuals are NOT used for this decision (they measure stored left/right asymmetry, family A).
# D-015: no garment-level quarantine for vertex-only deviation; the comparison below is reported as a diagnostic
QUARANTINE_VERTEX_DEV = False
# D-014: a harvested mirror whose panels are not reflections of each other within this in the program's OWN output
# is not a rule of the final pattern (the program mirrors, then projects each sleeve cap separately): it is removed
# from the relation set and logged in graph.meta.dropped_mirror_inexact
MIRROR_EXACT_TOL_MM = 0.5
# D-017 label-noise filter on supervision ("is the declaration still credible on the stored geometry?"), using only
# CONVENTIONS §4 constants (SewCheck CheckConfig defaults): a declared seam_equal / ease stays a training target while
# long/short <= 1 + ease_loose_ratio (1.08); a declared gather(r) while |measured r - r| <= gather_ratio_warn (0.05).
# Outside the band and not explained by program lineage (meta.declared_via) -> intent_uncertain. The type is never
# changed; SewCheck still evaluates the relation as declared. (Supersedes the D-014 3 mm pair rule.)
# D-014 separating test for re-runs that only moved vertices: quarantine them only if they are worse than the
# matched garments by more than this at p95 on any edge-level type
VERTEX_DEV_TEST_TYPES = ("seam_equal", "ease", "gather", "dart", "dimension")
VERTEX_DEV_TEST_P95_MM = 0.5
# D-015 misalignment test: a panel deviates when its re-run vertices move more than this; uncertain relations of the
# vertex-deviation garments must concentrate on relations incident to deviating panels. If the uncertain rate among
# relations between two NON-deviating panels exceeds this multiple of the matched garments' uncertain rate, the
# garments with such relations are quarantined as label_misaligned.
PANEL_DEV_MM = 0.5
MISALIGNED_RATE_FACTOR = 2.0       # D-022: pooled over all harvested batches, quarantine only when the ratio is >= this,
MISALIGNED_P_MAX = 0.01             # the one-sided Poisson p < this,
MISALIGNED_MIN_RATE = 0.005         # and the deviating group's residual rate >= this (systematic, not filter noise)
DESIGN_GLOBS = ("*design_params*.yaml", "design_params.yaml", "*design*.yaml")
BODY_GLOBS = ("*body_measurements*.yaml", "body_measurements.yaml", "*body*.yaml")
NEUTRAL_BODY_DIRS = ("default_body",)
NEUTRAL_BODY_ID = "neutral"


# ---------------------------------------------------------------------------------------------
# backends
# ---------------------------------------------------------------------------------------------
def resolve_backend(pygarment: Any = "auto") -> Tuple[Any, str]:
    """-> (module-like object or None, backend name)."""
    if pygarment is None or pygarment == "auto":
        try:
            return import_pygarment(), "pygarment"
        except HarvestUnavailable:
            return None, "none"
    if pygarment == "pygarment":
        return import_pygarment(), "pygarment"
    if pygarment == "fake":
        from .stub import FakePygarment
        return FakePygarment(), "fake"
    if pygarment == "none":
        return None, "none"
    if isinstance(pygarment, str):
        raise ValueError(f"unknown backend {pygarment!r}")
    from .stub import FakePygarment
    return pygarment, ("fake" if isinstance(pygarment, FakePygarment) else "pygarment")


def _unwrap(d: Any, key: str) -> Dict[str, Any]:
    if d is None:
        return {}
    if isinstance(d, (str, Path)):
        import yaml
        d = yaml.safe_load(Path(d).read_text()) or {}
    return dict(d.get(key, d)) if isinstance(d, dict) else {}


def _plain(x: Any) -> Any:
    return json.loads(json.dumps(x, default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o)))


def _make_body(pyg: Any, body: Any) -> Tuple[Any, Optional[str]]:
    """Body object for the garment factory. Real pygarment loads a yaml path; dicts are written to a temp file."""
    cls = resolve_target(pyg, "body_class")
    if not isinstance(body, (dict, str, Path)):
        return body, None
    if isinstance(body, dict):
        from .stub import FakePygarment
        if isinstance(pyg, FakePygarment):
            return cls({"body": _unwrap(body, "body")}), None
        import yaml
        fd, tmp = tempfile.mkstemp(suffix="_body.yaml")
        with os.fdopen(fd, "w") as f:
            yaml.safe_dump({"body": _unwrap(body, "body")}, f)
        return cls(tmp), tmp
    return cls(str(body)), None


def harvest_design(design_params: Dict[str, Any], body: Any, *, pygarment: Any = None, name: str = "garment",
                   fill_uncovered: bool = True) -> Tuple[Pattern, ConstraintGraph]:
    """Run the garment program for (design, body) with hooks installed and return the CCW Pattern (mm) and
    its harvested ConstraintGraph. `pygarment=None` imports the real package (HarvestUnavailable if absent)."""
    pyg, backend = resolve_backend("pygarment" if pygarment is None else pygarment)
    if pyg is None:
        raise HarvestUnavailable("harvest_design needs a pygarment backend")
    design = _unwrap(design_params, "design")
    rec = HarvestRecorder()
    for path, v in _walk(design):
        if path and isinstance(v, (int, float)) and not isinstance(v, bool):
            rec.design_values[".".join(path)] = float(v)
    tmp = None
    install_hooks(rec, pyg)
    try:
        body_obj, tmp = _make_body(pyg, body)
        factory = resolve_target(pyg, "garment_factory")
        garment = factory(name, body_obj, track_design(design))
        pat_obj = garment.assembly()
        spec = getattr(pat_obj, TARGETS["_attrs"]["pattern_spec"], pat_obj)
        tree = tree_panels(garment)
        rec.ancestors = tree_ancestors(garment)
    finally:
        uninstall_hooks()
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    spec = _plain(spec)
    pattern = load_garmentcode(spec, name=name)
    graph = rec.finalize(spec, pattern, fill_uncovered=fill_uncovered, tree=tree)
    pattern.meta["design"] = _plain(design)
    pattern.meta["harvest"] = {"harvest_version": HARVEST_VERSION, "mode": "hooks", "backend": backend}
    graph.meta["name"] = name
    return pattern, graph


# ---------------------------------------------------------------------------------------------
# fallback: stitches + declared design intent (no pygarment)
# ---------------------------------------------------------------------------------------------
RUFFLE_KEYS = ("ruffle", "gather", "top_ruffle", "bottom_ruffle", "ruffle_factor")


def _walk(d: Any, path: Tuple[str, ...] = ()):
    if isinstance(d, dict):
        if "v" in d and not isinstance(d["v"], dict):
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
    """Ruffle-type design parameters with value > 1.03 (same rule as _prototype/intent.py)."""
    out = []
    for path, v in _walk(design or {}):
        if path and any(k in path[-1].lower() for k in RUFFLE_KEYS):
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if fv > 1.03:
                out.append((".".join(path), fv))
    return out


def fallback_graph(pattern: Pattern, design: Optional[Dict[str, Any]] = None, tol: float = 0.05) -> ConstraintGraph:
    """Seam relations from the stitch list, intent from DECLARED ruffle factors (program-heuristic).

    A stitch is labelled gather only if its measured ratio matches a declared ruffle factor within `tol`;
    ratios <= 1.01 are plain; anything else stays `unknown` (-> seam_equal flagged intent_missing, so a real
    mismatch counts against the pattern). Provenance 'derived' throughout."""
    factors = declared_ruffle_factors(design if design is not None else pattern.meta.get("design", {}))
    for s in pattern.stitches:
        La, Lb = pattern.edge(s.a).length(), pattern.edge(s.b).length()
        ratio = max(La, Lb) / max(min(La, Lb), 1e-9)
        if ratio <= 1.01:
            s.type, s.intent_source = "plain", "program-heuristic"
            continue
        match = [(p, f) for (p, f) in factors if abs(ratio - f) / f <= tol]
        if match and match[0][1] >= 1.0 + GATHER_MIN - 1e-9:
            s.type, s.intent_source = "gather", "program-heuristic"
            s.meta["ratio"], s.meta["declared_param"] = match[0][1], match[0][0]
        elif match:
            # a declared ruffle below the gather minimum is ease, as in the hook path (docs/harvest.md table);
            # labelling it gather raised ConstraintError and lost 13/200 GCD garments
            s.type, s.intent_source = "ease", "program-heuristic"
            s.meta["r_max"], s.meta["declared_param"] = match[0][1] - 1.0, match[0][0]
            s.meta["ruffle_below_gather_min"] = match[0][1]
        else:
            s.type, s.intent_source = "unknown", "none"
            s.meta["unexplained_ratio"] = ratio
    g = seam_relations_from_stitches(pattern, provenance="derived")
    for n, c in enumerate(g.constraints):
        s = pattern.stitches[c.meta["stitch"]]
        c.id = f"d:{n}"
        if c.type == "gather":
            if pattern.edge(c.args["a"]).length() < pattern.edge(c.args["b"]).length():
                c.args["a"], c.args["b"] = c.args["b"], c.args["a"]    # gathered side first
            c.meta["declared_param"] = s.meta.get("declared_param")
        if s.type == "unknown":
            c.meta["intent_missing"] = True
        c.meta["lineage"] = {"hook": None, "fallback": "stitches+design_intent"}
    g.meta.update({"source": "harvest", "mode": "fallback", "harvest_version": HARVEST_VERSION,
                   "declared_ruffle_factors": factors, "counts": g.summary()})
    return g


# ---------------------------------------------------------------------------------------------
# GCD folder handling
# ---------------------------------------------------------------------------------------------
def find_garment_dirs(spec_dir: Union[str, Path]) -> List[Path]:
    out = set()
    # followlinks: pilot subsets are symlink trees into the read-only shared dataset (scripts/make_pilot_subset.py)
    for dirpath, _dirs, files in os.walk(spec_dir, followlinks=True):
        if any(f.endswith("_specification.json") for f in files):
            out.add(Path(dirpath))
    return sorted(out)


def _first(gdir: Path, globs: Sequence[str], exclude: Sequence[str] = ()) -> Optional[Path]:
    for g in globs:
        hits = sorted(p for p in gdir.glob(g) if not any(x in p.name for x in exclude))
        if hits:
            return hits[0]
    return None


# D-016: random-body measurement yamls carry no id; they are exact copies of the GCD body archive's
# measurements/<NNNNN>.yaml (all 1,000 pilot random bodies match one archive body at 4 decimals, no collisions).
# SEWABLE_BODY_ARCHIVE = directory of those yamls (extracted to ~/cache) -> body ids 'body_<NNNNN>'.
BODY_ARCHIVE_ENV = "SEWABLE_BODY_ARCHIVE"
BODY_MATCH_DECIMALS = 4
_BODY_INDEX: Optional[Tuple[str, Tuple[str, ...], Dict[Tuple[float, ...], str]]] = None


def _body_archive_index() -> Optional[Tuple[Tuple[str, ...], Dict[Tuple[float, ...], str]]]:
    global _BODY_INDEX
    root = os.environ.get(BODY_ARCHIVE_ENV)
    if not root:
        return None
    if _BODY_INDEX is None or _BODY_INDEX[0] != root:
        import yaml
        files = sorted(Path(root).glob("*.yaml"))
        if not files:
            raise FileNotFoundError(f"{BODY_ARCHIVE_ENV}={root} has no measurement yamls")
        keys: Tuple[str, ...] = ()
        idx: Dict[Tuple[float, ...], str] = {}
        for f in files:
            b = yaml.safe_load(f.read_text())["body"]
            keys = keys or tuple(sorted(b))
            k = tuple(round(float(b[x]), BODY_MATCH_DECIMALS) for x in keys)
            if k in idx:
                raise ValueError(f"body archive collision: {f.stem} and {idx[k]}")
            idx[k] = f.stem
        _BODY_INDEX = (root, keys, idx)
    return _BODY_INDEX[1], _BODY_INDEX[2]


def body_id_for(gdir: Path, body: Dict[str, Any]) -> str:
    """'neutral' under default_body/, else an explicit id field, else the GCD body archive id 'body_<NNNNN>' (when
    SEWABLE_BODY_ARCHIVE is set, D-016), else a hash of the measurements."""
    if any(part in NEUTRAL_BODY_DIRS for part in gdir.parts):
        return NEUTRAL_BODY_ID
    for k in ("body_id", "id", "name"):
        if isinstance(body.get(k), str):
            return body[k]
    arch = _body_archive_index()
    if arch is not None:
        keys, idx = arch
        if all(k in body for k in keys):
            hit = idx.get(tuple(round(float(body[k]), BODY_MATCH_DECIMALS) for k in keys))
            if hit is not None:
                return f"body_{hit}"
    items = sorted((k, round(float(v), 3)) for k, v in body.items() if isinstance(v, (int, float)))
    return "b" + hashlib.sha1(json.dumps(items).encode()).hexdigest()[:12]


def garment_files(gdir: Path) -> Dict[str, Optional[Path]]:
    spec = sorted(gdir.glob(SPEC_GLOB))
    return {"spec": spec[0] if spec else None,
            "design": _first(gdir, DESIGN_GLOBS),
            "body": _first(gdir, BODY_GLOBS, exclude=("design",))}


def _compare(ref: Pattern, got: Pattern) -> Dict[str, Any]:
    """Re-run vs stored spec. `match`: same panels and stitches and every vertex within 0.5 mm. `topology_equal`:
    same panel names, edge counts, CW/CCW reversal and stitch set, i.e. edge identities line up even if vertices
    moved (D-009: such garments keep their harvested labels on the stored geometry)."""
    out: Dict[str, Any] = {"panels_match": set(ref.panels) == set(got.panels),
                           "n_stitches": [len(ref.stitches), len(got.stitches)]}
    devs: List[float] = []
    panel_dev: Dict[str, float] = {}
    for name in set(ref.panels) & set(got.panels):
        a, b = ref.panels[name].vertices, got.panels[name].vertices
        if a.shape != b.shape:
            out.setdefault("vertex_count_mismatch", []).append(name)
            continue
        if len(a):
            d = np.linalg.norm(a - b, axis=1)
            devs.extend(d.tolist())
            if float(d.max()) > PANEL_DEV_MM:
                panel_dev[name] = round(float(d.max()), 4)
    out["panel_dev_mm"] = panel_dev            # D-015: panels whose re-run moved (> PANEL_DEV_MM)
    dev = max(devs) if devs else 0.0
    out["max_vertex_dev_mm"] = dev
    out["vertex_dev_p95_mm"] = float(np.percentile(devs, 95)) if devs else 0.0
    out["match"] = bool(out["panels_match"] and len(ref.stitches) == len(got.stitches)
                        and "vertex_count_mismatch" not in out and dev < 0.5)
    stitches = lambda p: {frozenset({tuple(s.a), tuple(s.b)}) for s in p.stitches}
    out["topology_equal"] = bool(
        out["panels_match"] and "vertex_count_mismatch" not in out
        and all(ref.panels[n].n_edges() == got.panels[n].n_edges()
                and bool(ref.panels[n].meta.get("reversed")) == bool(got.panels[n].meta.get("reversed")) for n in ref.panels)
        and stitches(ref) == stitches(got))
    return out


def drop_inexact_mirrors(program_pattern: Pattern, graph: ConstraintGraph) -> int:
    """D-011 (2) / D-014: evaluate each mirror relation on the program's own re-run geometry. A mirror that does not
    hold there is not declared by the program's output and is removed (graph.meta.dropped_mirror_inexact); one that
    holds there but not on the stored geometry stays (stored data broke a declared symmetry: family A)."""
    res = {it["id"]: it for it in check_consistency(program_pattern, graph, tol_mm=MIRROR_EXACT_TOL_MM)["per_constraint"]}
    keep, dropped = [], []
    for c in graph.constraints:
        r = res.get(c.id, {}).get("residual_mm") if c.type == "mirror" else None
        r = float("inf") if r == "inf" else r
        if isinstance(r, float) and r > MIRROR_EXACT_TOL_MM:
            dropped.append({"id": c.id, "panel_a": c.args.get("panel_a"), "panel_b": c.args.get("panel_b"),
                            "program_residual_mm": r if r != float("inf") else "inf"})
        else:
            keep.append(c)
    graph.constraints[:] = keep
    graph.meta.setdefault("dropped_mirror_inexact", []).extend(dropped)
    return len(dropped)


# D-020 credibility test of a declaration on the stored geometry: ratio band around the DECLARED factor r, or an
# absolute residual within pygarment's own interface warning tolerance; either suffices
CREDIBLE_BAND = {"seam_equal": 0.08, "ease": 0.05, "gather": 0.05}
CREDIBLE_ABS_MM = 3.0
EDGE_DRIFT_TOL_MM = 0.5          # stored vs re-run arc length of an edge (D-017 revised B2)


def declared_factor(c: Any) -> Optional[float]:
    """The factor a seam relation declares (never measured): seam_equal 1, ease 1 + r_max (long side `a`), gather r."""
    if c.type == "seam_equal":
        return 1.0
    if c.type == "ease":
        return 1.0 + float(c.args["r_max"])
    if c.type == "gather":
        return float(c.args["r"])
    return None


def declaration_credible(pattern: Pattern, c: Any, band: Optional[float] = None,
                         abs_mm: float = CREDIBLE_ABS_MM) -> Optional[bool]:
    """D-020 / D-025: does the declared seam relation fit the stored geometry? Credible when its seam-line residual
    (`check.seamline.seam_line_residual`) is <= 3 mm, or the ratio lies in the band around the DECLARED factor:
    seam_equal max/min - 1 <= 0.08; gather |la/lb - r| <= 0.05 (point test); ease la/lb in the declared interval
    [1 - 0.05, 1 + r_max + 0.05]. r is never taken from the geometry (rule 1). None for non-seam types or
    unresolvable edges."""
    r = declared_factor(c)
    if r is None:
        return None
    try:
        la, lb = pattern.edge(tuple(c.args["a"])).length(), pattern.edge(tuple(c.args["b"])).length()
    except (KeyError, IndexError):
        return None
    if min(la, lb) <= 0:
        return False
    arg = c.args.get("r") if c.type == "gather" else c.args.get("r_max")
    if seam_line_residual(c.type, la, lb, arg) <= abs_mm + 1e-9:
        return True
    w = CREDIBLE_BAND[c.type] if band is None else band
    if c.type == "seam_equal":
        return max(la, lb) / min(la, lb) - 1.0 <= w + 1e-12
    if c.type == "ease":
        return 1.0 - w - 1e-12 <= la / lb <= r + w + 1e-12
    return abs(la / lb - r) <= w + 1e-12


def apply_label_noise_filter(pattern: Pattern, graph: ConstraintGraph) -> int:
    """D-017 / D-020: classify every seam declaration that does not fit the stored geometry (`declaration_credible`
    False); relations whose factor the program declares through lineage (`meta.declared_via`) are never flagged.
    - `meta.program_mismatch_unexplained`: the program's own interfaces mismatch > 3 mm and no design parameter
      declares the factor (`meta.program_factor_unexplained`) - a property of GCD, kept with its declared intent,
      reported in the census, not a training target unless `include_program_mismatch_unexplained`;
    - `meta.intent_uncertain` with `meta.uncertain_cause` 'stored_run_drift' (an edge's stored length differs from the
      re-run by > 0.5 mm; family A) or 'residual' (the D-020 freeze criterion (iv) count).
    Idempotent, so existing harvests can be re-flagged. Returns the number of intent_uncertain relations."""
    n = n_pmu = 0
    for c in graph.constraints:
        for k in ("intent_uncertain", "uncertain_cause", "program_mismatch_unexplained"):
            c.meta.pop(k, None)
        if c.meta.get("declared_via"):
            continue
        if declaration_credible(pattern, c) is not False:
            continue
        drift = c.meta.get("edge_drift_mm")
        if c.meta.get("program_factor_unexplained"):
            c.meta["program_mismatch_unexplained"] = True
            n_pmu += 1
            continue
        c.meta["intent_uncertain"] = True
        c.meta["uncertain_cause"] = ("stored_run_drift" if drift is not None and float(drift) > EDGE_DRIFT_TOL_MM
                                     else "residual")
        n += 1
    graph.meta["n_intent_uncertain"] = n
    graph.meta["n_program_mismatch_unexplained"] = n_pmu
    graph.meta["label_filter"] = "D-020"
    return n


def record_edge_drift(stored: Pattern, rerun: Pattern, graph: ConstraintGraph) -> None:
    """D-017 (revised): per seam relation, the larger |stored - re-run| arc length of its two edges
    (`meta.edge_drift_mm`). A residual is a label error (B2) only when both edges kept their length in the re-run;
    otherwise it is stored-run drift (family A)."""
    for c in graph.constraints:
        if c.type not in ("seam_equal", "ease", "gather"):
            continue
        try:
            d = max(abs(stored.edge(tuple(c.args[k])).length() - rerun.edge(tuple(c.args[k])).length()) for k in ("a", "b"))
        except (KeyError, IndexError):
            continue
        c.meta["edge_drift_mm"] = round(float(d), 4)


def _onto_stored(stored: Pattern, got: Pattern) -> Pattern:
    """Copy program intent (stitch type / intent_source / meta) from the re-run onto the stored pattern; edge refs are
    identical because the topology is equal. The harvested graph then refers to the stored geometry."""
    by_key = {frozenset({tuple(s.a), tuple(s.b)}): s for s in got.stitches}
    for s in stored.stitches:
        g = by_key[frozenset({tuple(s.a), tuple(s.b)})]
        s.type, s.intent_source = g.type, g.intent_source
        s.meta.update(g.meta)
    for k, v in got.meta.items():
        if k in ("design", "harvest") or k not in stored.meta:   # program-side meta always comes from the re-run
            stored.meta[k] = v
    return stored


GCD_BODY_FOLDERS = ("default_body", "random_body")


def gcd_location(gdir: Union[str, Path]) -> Tuple[Optional[str], Optional[str]]:
    """(batch, body_folder) of a GCD garment folder `.../garments_5000_<k>/<body_folder>/<design_id>`; (None, None)
    outside the GCD layout (synthetic trees)."""
    parts = Path(gdir).resolve().parts      # pilots are symlink trees: name the real batch
    for i in range(len(parts) - 2, 0, -1):
        if parts[i] in GCD_BODY_FOLDERS:
            return parts[i - 1], parts[i]
    return None, None


def sample_id(design_id: str, body_id: str, batch: Optional[str], body_folder: Optional[str]) -> str:
    """D-012: `<batch>__<body_folder>__<design_id>` inside the GCD layout (design ids repeat across batches, e.g.
    3,179 shared by garments_5000_12/13), `<design_id>__<body_id>` elsewhere."""
    if batch and body_folder:
        return f"{batch}__{body_folder}__{design_id}"
    return f"{design_id}__{body_id}"


def harvest_garment_dir(gdir: Union[str, Path], backend: Any = "auto", tol_mm: float = 0.5) -> Dict[str, Any]:
    """Harvest one GCD garment folder. Returns {id, design_id, body_id, mode, pattern, graph, consistency, ...}."""
    gdir = Path(gdir)
    files = garment_files(gdir)
    if files["spec"] is None:
        raise FileNotFoundError(f"no {SPEC_GLOB} in {gdir}")
    design_id = files["spec"].name[: -len("_specification.json")] or gdir.name
    design = _unwrap(files["design"], "design") if files["design"] else {}
    body = _unwrap(files["body"], "body") if files["body"] else {}
    body_id = body_id_for(gdir, body)
    pyg, bname = resolve_backend(backend)
    t0 = time.time()
    batch, body_folder = gcd_location(gdir)
    rec: Dict[str, Any] = {"id": sample_id(design_id, body_id, batch, body_folder), "design_id": design_id,
                           "body_id": body_id, "batch": batch, "body_folder": body_folder, "dir": str(gdir),
                           "backend": bname}
    stored = load_garmentcode(files["spec"], name=design_id)
    rec["median_extent_mm"] = round(median_extent(stored.panels), 2)
    rec["extent_tail"] = is_extent_tail(rec["median_extent_mm"])   # D-019 point 3: kept, flagged
    pattern = graph = None
    if pyg is not None and design:
        try:
            body_arg = body if bname == "fake" or files["body"] is None else files["body"]
            pattern, graph = harvest_design(design, body_arg, pygarment=pyg, name=design_id)
            rec["mode"] = "hooks"
            cmp_ = rec["reinstantiation"] = _compare(stored, pattern)
            drop_inexact_mirrors(pattern, graph)
            if cmp_["topology_equal"]:
                # D-009: labels are topological; evaluate and ship them on the STORED geometry
                record_edge_drift(stored, pattern, graph)
                pattern = _onto_stored(stored, pattern)
                # vertex-only deviations are kept here and judged as a group by vertex_dev_separating_test (D-014)
            else:
                # panel / edge / stitch structure differs: edge refs may be misaligned -> quarantine (not in shards)
                rec["quarantined"] = "re-instantiated topology differs from the stored spec"
        except Exception as exc:  # fall back, but say why
            rec["hooks_error"] = f"{type(exc).__name__}: {exc}"
            rec["hooks_traceback"] = traceback.format_exc(limit=5)
            pattern = graph = None
    if pattern is None:
        pattern = stored
        pattern.meta["design"] = design
        graph = fallback_graph(pattern, design)
        rec["mode"] = "fallback"
    for meta in (pattern.meta, graph.meta):
        meta.update({"harvest_version": HARVEST_VERSION, "design_id": design_id, "body_id": body_id,
                     "batch": batch, "body_folder": body_folder, "sample_id": rec["id"], "harvest_mode": rec["mode"]})
    pattern.meta["body"] = body
    if rec.get("reinstantiation"):
        r_ = rec["reinstantiation"]
        pattern.meta["reinstantiation"] = graph.meta["reinstantiation"] = {
            "match": r_["match"], "topology_equal": r_["topology_equal"], "vertex_dev_p95_mm": r_["vertex_dev_p95_mm"],
            "max_vertex_dev_mm": r_["max_vertex_dev_mm"], "panel_dev_mm": r_.get("panel_dev_mm", {})}
    if rec.get("quarantined"):
        pattern.meta["quarantined"] = graph.meta["quarantined"] = rec["quarantined"]
    pattern.meta["median_extent_mm"] = rec["median_extent_mm"]
    if rec["extent_tail"]:
        pattern.meta["extent_tail"] = graph.meta["extent_tail"] = True
    apply_label_noise_filter(pattern, graph)
    rec["consistency"] = check_consistency(pattern, graph, tol_mm=tol_mm)
    rec["pattern"], rec["graph"] = pattern, graph
    rec["seconds"] = round(time.time() - t0, 4)
    return rec


def garment_family(design: Any) -> str:
    """'<upper>/<wb>/<bottom>' from a GarmentCode design's meta block (None parts as '-')."""
    m = (design or {}).get("meta") if isinstance(design, dict) else None
    parts = []
    for k in ("upper", "wb", "bottom"):
        v = (m or {}).get(k)
        v = v.get("v") if isinstance(v, dict) else v
        parts.append(str(v) if v else "-")
    return "/".join(parts)


def _summary_line(rec: Dict[str, Any], paths: Dict[str, str]) -> Dict[str, Any]:
    c = rec.get("consistency", {})
    return {"id": rec["id"], "design_id": rec["design_id"], "body_id": rec["body_id"], "batch": rec.get("batch"),
            "body_folder": rec.get("body_folder"), "dir": rec.get("dir"), "mode": rec.get("mode"),
            "family": garment_family((rec.get("pattern").meta or {}).get("design") if rec.get("pattern") else None),
            "backend": rec.get("backend"), "counts": rec["graph"].summary() if rec.get("graph") else {},
            "all_pass": c.get("all_pass"), "coverage": c.get("coverage"), "max_residual_mm": c.get("max_residual_mm"),
            "reinstantiation": rec.get("reinstantiation"), "hooks_error": rec.get("hooks_error"),
            "quarantined": rec.get("quarantined"), "program_warnings": _program_warnings(rec.get("graph")),
            "median_extent_mm": rec.get("median_extent_mm"), "extent_tail": rec.get("extent_tail"),
            "n_dropped_mirror_inexact": len((rec["graph"].meta or {}).get("dropped_mirror_inexact", [])) if rec.get("graph") else 0,
            "n_intent_uncertain": (rec["graph"].meta or {}).get("n_intent_uncertain", 0) if rec.get("graph") else 0,
            "n_program_mismatch_unexplained": ((rec["graph"].meta or {}).get("n_program_mismatch_unexplained", 0)
                                               if rec.get("graph") else 0),
            "seconds": rec.get("seconds"), **paths}


def _program_warnings(graph: Optional[ConstraintGraph]) -> Optional[Dict[str, Any]]:
    """Stitching rules whose projected interface lengths differ beyond pygarment's warning tolerance (D-007)."""
    if graph is None:
        return None
    rules: Dict[Any, float] = {}
    for c in graph.constraints:
        if "program_mismatch_mm" in c.meta:
            rules[c.meta.get("rule_seq")] = float(c.meta["program_mismatch_mm"])
    warned = {k: v for k, v in rules.items() if abs(v) > PROGRAM_WARN_TOL_MM}
    return {"n_rules": len(rules), "n_warned": len(warned), "max_abs_mm": max((abs(v) for v in rules.values()), default=0.0)}


def _job(args) -> Dict[str, Any]:
    gdir, backend, out_dir, tol, overwrite = args
    try:
        rec = harvest_garment_dir(gdir, backend, tol)
    except Exception as exc:
        return {"id": Path(gdir).name, "dir": str(gdir), "error": f"{type(exc).__name__}: {exc}"}
    paths = {}
    if out_dir is not None:
        p = Path(out_dir) / f"{rec['id']}.pattern.json"
        q = Path(out_dir) / f"{rec['id']}.constraints.json"
        if not overwrite and (p.exists() or q.exists()):   # D-012: never overwrite another garment's files silently
            return {"id": rec["id"], "dir": str(gdir), "error": f"output exists: {p.name} (use overwrite)"}
        rec["pattern"].save(p)
        rec["graph"].save(q)
        paths = {"pattern_path": str(p), "constraints_path": str(q)}
    line = _summary_line(rec, paths)
    line["_pattern"] = rec["pattern"].to_json()
    line["_graph"] = rec["graph"].to_json()
    return line


def _backend_name(pygarment: Any) -> str:
    if isinstance(pygarment, str) or pygarment is None:
        return pygarment or "auto"
    return resolve_backend(pygarment)[1]


def iter_harvest(spec_dir, out_dir=None, workers: int = 1, *, pygarment: Any = "auto",
                 tol_mm: float = 0.5, overwrite: bool = False) -> Iterator[Dict[str, Any]]:
    """Yield one summary line per garment folder (with '_pattern' / '_graph' JSON attached)."""
    dirs = find_garment_dirs(spec_dir)
    if workers <= 1 or not isinstance(pygarment, (str, type(None))):
        backend = pygarment if not isinstance(pygarment, str) else pygarment
        for d in dirs:
            yield _job((d, backend, out_dir, tol_mm, overwrite))
        return
    name = _backend_name(pygarment)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for line in ex.map(_job, [(d, name, out_dir, tol_mm, overwrite) for d in dirs], chunksize=8):
            yield line


def vertex_dev_separating_test(out_dir: Union[str, Path]) -> Dict[str, Any]:
    """D-014: compare stored-geometry residuals of garments whose re-run only moved vertices against matched
    garments, per edge-level type (median, p95). `quarantine` is true when the vertex-deviation group is worse by
    more than VERTEX_DEV_TEST_P95_MM at p95 on any of VERTEX_DEV_TEST_TYPES."""
    out = Path(out_dir)
    groups: Dict[str, Dict[str, List[float]]] = {"matched": {}, "vertex_dev": {}}
    ids: List[str] = []
    for line in (out / "harvest_index.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        ri = d.get("reinstantiation") or {}
        if "error" in d or not ri.get("topology_equal"):
            continue
        g = "matched" if ri.get("match") else "vertex_dev"
        if g == "vertex_dev":
            ids.append(d["id"])
        p, gr = Pattern.load(d["pattern_path"]), ConstraintGraph.load(d["constraints_path"])
        for it in check_consistency(p, gr)["per_constraint"]:
            if it["type"] in VERTEX_DEV_TEST_TYPES and it.get("residual_mm") is not None:
                r = it["residual_mm"]
                groups[g].setdefault(it["type"], []).append(1e9 if r == "inf" else float(r))
    per_type, worse = {}, []
    for t in VERTEX_DEV_TEST_TYPES:
        a, b = groups["matched"].get(t, []), groups["vertex_dev"].get(t, [])
        if not a or not b:
            per_type[t] = {"n_matched": len(a), "n_vertex_dev": len(b)}
            continue
        pa, pb = float(np.percentile(a, 95)), float(np.percentile(b, 95))
        per_type[t] = {"n_matched": len(a), "n_vertex_dev": len(b), "median_matched": float(np.median(a)),
                       "median_vertex_dev": float(np.median(b)), "p95_matched": pa, "p95_vertex_dev": pb}
        if pb - pa > VERTEX_DEV_TEST_P95_MM:
            worse.append(t)
    return {"decision": "D-014", "p95_tol_mm": VERTEX_DEV_TEST_P95_MM, "per_type": per_type, "worse_types": worse,
            "quarantine": bool(worse) and QUARANTINE_VERTEX_DEV, "n_vertex_dev": len(ids), "vertex_dev_ids": ids}


def poisson_sf(k: int, lam: float) -> float:
    """P(X >= k) for X ~ Poisson(lam)."""
    if k <= 0:
        return 1.0
    if lam <= 0:
        return 0.0
    term = math.exp(-lam)
    cdf = term
    for i in range(1, k):
        term *= lam / i
        cdf += term
    return max(0.0, 1.0 - cdf)


def misalignment_decision(m_unc: int, m_all: int, nd_unc: int, nd_all: int) -> Dict[str, Any]:
    """D-022 rule on residual-uncertain counts (matched vs deviating non-incident): misaligned when the rate ratio
    >= MISALIGNED_RATE_FACTOR, the one-sided Poisson p (observed deviating count against the matched rate) <
    MISALIGNED_P_MAX and the deviating rate >= MISALIGNED_MIN_RATE."""
    rate_m = m_unc / m_all if m_all else float("nan")
    rate_nd = nd_unc / nd_all if nd_all else float("nan")
    expected = rate_m * nd_all if m_all else float("nan")
    ratio = rate_nd / rate_m if m_all and nd_all and rate_m > 0 else (float("inf") if nd_unc else float("nan"))
    p = poisson_sf(nd_unc, expected) if np.isfinite(expected) else float("nan")
    misaligned = bool(np.isfinite(rate_nd) and np.isfinite(p) and ratio >= MISALIGNED_RATE_FACTOR
                      and p < MISALIGNED_P_MAX and rate_nd >= MISALIGNED_MIN_RATE)
    return {"decision": "D-022", "n_uncertain_matched": m_unc, "n_relations_matched": m_all,
            "n_uncertain_dev_nonincident": nd_unc, "n_relations_dev_nonincident": nd_all,
            "uncertain_rate_matched": rate_m, "uncertain_rate_dev_nonincident": rate_nd,
            "expected_dev_nonincident": expected, "ratio": ratio, "poisson_p": p,
            "thresholds": {"ratio": MISALIGNED_RATE_FACTOR, "p": MISALIGNED_P_MAX, "min_rate": MISALIGNED_MIN_RATE},
            "misaligned": misaligned}


def pooled_misalignment_test(out_dirs: Sequence[Union[str, Path]]) -> Dict[str, Any]:
    """D-022: the misalignment test pooled over harvest runs (one per GCD batch). Per-batch results are reported;
    quarantine ids (garments with a residual-uncertain relation between non-deviating panels) only when the pooled
    decision triggers."""
    per, flagged = {}, []
    tot = [0, 0, 0, 0]
    for d in out_dirs:
        m = misalignment_test(d)
        per[str(d)] = {k: m[k] for k in ("n_uncertain_matched", "n_relations_matched", "n_uncertain_dev_nonincident",
                                         "n_relations_dev_nonincident", "ratio", "poisson_p", "misaligned")}
        tot = [a + b for a, b in zip(tot, (m["n_uncertain_matched"], m["n_relations_matched"],
                                           m["n_uncertain_dev_nonincident"], m["n_relations_dev_nonincident"]))]
        flagged += m["garments_with_nonincident_uncertain"]
    res = misalignment_decision(*tot)
    res.update(per_batch=per, n_garments_with_nonincident_uncertain=len(flagged),
               quarantine_ids=flagged if res["misaligned"] else [])
    return res


def misalignment_test(out_dir: Union[str, Path]) -> Dict[str, Any]:
    """D-015 separating test. For vertex-deviation garments (topology equal, re-run moved), classify every
    intent_uncertain seam relation by incidence: does it touch a deviating panel (meta.reinstantiation.panel_dev_mm)?
    Compare the uncertain rate among relations between two non-deviating panels with the matched garments' uncertain
    rate; above MISALIGNED_RATE_FACTOR x, garments that have such relations are listed for quarantine
    (label_misaligned). Also counts uncertain relations by garment family and incidence, and by relation type
    for the matched and the deviating-non-incident groups (which types carry an excess). D-022: the uncertain class
    is the residual cause only (fits neither the geometry nor any explanation); `misaligned` is this run's own D-022
    decision, reported; quarantine is decided pooled over all batches (`pooled_misalignment_test`, at shard build)."""
    out = Path(out_dir)
    seam = ("seam_equal", "ease", "gather")
    m_unc = m_all = nd_unc = nd_all = 0
    flagged: List[str] = []
    by_family: Dict[str, Dict[str, int]] = {}
    by_type: Dict[str, Dict[str, List[int]]] = {t: {"matched": [0, 0], "dev_nonincident": [0, 0]} for t in seam}
    for line in (out / "harvest_index.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        ri = d.get("reinstantiation") or {}
        if "error" in d or not ri.get("topology_equal"):
            continue
        g = ConstraintGraph.load(d["constraints_path"])
        dev = set(((g.meta or {}).get("reinstantiation") or {}).get("panel_dev_mm") or ri.get("panel_dev_mm") or {})
        fam = str(d.get("family"))
        row = by_family.setdefault(fam, {"uncertain_matched": 0, "uncertain_incident_dev": 0, "uncertain_other_dev": 0})
        has_other = False
        for c in g.constraints:
            if c.type not in seam:
                continue
            unc = bool(c.meta.get("intent_uncertain")) and c.meta.get("uncertain_cause", "residual") == "residual"
            if ri.get("match"):
                m_all += 1
                m_unc += unc
                row["uncertain_matched"] += unc
                by_type[c.type]["matched"][0] += unc
                by_type[c.type]["matched"][1] += 1
                continue
            incident = c.args["a"][0] in dev or c.args["b"][0] in dev
            if incident:
                row["uncertain_incident_dev"] += unc
            else:
                nd_all += 1
                nd_unc += unc
                by_type[c.type]["dev_nonincident"][0] += unc
                by_type[c.type]["dev_nonincident"][1] += 1
                row["uncertain_other_dev"] += unc
                has_other |= unc
        if has_other:
            flagged.append(d["id"])
    dec = misalignment_decision(m_unc, m_all, nd_unc, nd_all)
    return {**dec, "garments_with_nonincident_uncertain": flagged, "uncertain_by_family_incidence": by_family,
            "uncertain_by_type": {t: {grp: {"n_uncertain": u, "n_relations": n, "rate": u / n if n else float("nan")}
                                      for grp, (u, n) in v.items()} for t, v in by_type.items()}}


def _quarantine_from_tests(out: Path, lines: List[Dict[str, Any]], quarantined: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Append the vertex-deviation (diagnostic unless QUARANTINE_VERTEX_DEV) and misalignment quarantines."""
    fam_of = {d.get("id"): d.get("family") for d in lines}
    test = vertex_dev_separating_test(out)
    if test["quarantine"]:
        quarantined += [{"id": i, "reason": "re-instantiated vertices differ; group worse on " + ",".join(test["worse_types"])
                         + " (D-014 separating test)", "family": fam_of.get(i)} for i in test["vertex_dev_ids"]]
    mis = misalignment_test(out)     # reported per run; D-022 quarantine is pooled at shard build
    return {"vertex_dev_test": {k: v for k, v in test.items() if k != "vertex_dev_ids"},
            "misalignment_test": {k: v for k, v in mis.items() if k != "garments_with_nonincident_uncertain"}
            | {"n_garments_with_nonincident_uncertain": len(mis["garments_with_nonincident_uncertain"])}}


def harvest_directory(spec_dir, out_dir, workers: int = 1, *, pygarment: Any = "auto",
                      tol_mm: float = 0.5, overwrite: bool = False, selected_subset: bool = False) -> Dict[str, Any]:
    """Harvest every garment folder under `spec_dir`; write `<id>.pattern.json`, `<id>.constraints.json`,
    `harvest_index.jsonl` and `harvest_summary.json` into `out_dir`. The D-019 batch unit check is fatal unless
    `selected_subset` (a hand-picked set, e.g. the extent-tail re-harvest, whose median is not representative of its
    batch): then the summary records `batch_unit_check: "skipped (selected subset)"` and the values separately."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = n_err = 0
    modes: Dict[str, int] = {}
    counts: Dict[str, int] = {}
    n_pass = 0
    quarantined: List[Dict[str, Any]] = []
    fam_all: Dict[Any, int] = {}
    fam_mirror: Dict[Any, int] = {}
    t0 = time.time()
    with open(out / "harvest_index.jsonl", "w") as idx:
        for line in iter_harvest(spec_dir, out, workers, pygarment=pygarment, tol_mm=tol_mm, overwrite=overwrite):
            line.pop("_pattern", None)
            line.pop("_graph", None)
            idx.write(json.dumps(line, default=str) + "\n")
            n += 1
            if "error" in line:
                n_err += 1
                continue
            modes[line["mode"]] = modes.get(line["mode"], 0) + 1
            fam_all[line.get("family")] = fam_all.get(line.get("family"), 0) + 1
            fam_mirror[line.get("family")] = fam_mirror.get(line.get("family"), 0) + int(line.get("n_dropped_mirror_inexact") or 0)
            if line.get("quarantined"):
                quarantined.append({"id": line["id"], "reason": line["quarantined"], "family": line.get("family")})
            n_pass += bool(line["all_pass"])
            for k, v in line["counts"].items():
                counts[k] = counts.get(k, 0) + v
    all_lines = [json.loads(l) for l in (out / "harvest_index.jsonl").read_text().splitlines() if l.strip()]
    tests = _quarantine_from_tests(out, all_lines, quarantined)
    units = batch_unit_check(all_lines)
    check: Any = "skipped (selected subset)" if selected_subset else units
    summary = {"harvest_version": HARVEST_VERSION, "spec_dir": str(spec_dir), "n_garments": n, "n_errors": n_err,
               **tests,
               "modes": modes, "constraint_counts": counts, "consistency_pass": n_pass,
               "quarantined": quarantined,
               # D-011 (3): quarantine stratified by garment family and reason
               "quarantined_by_family": {f: {"n_garments": n,
                                             **{r: sum(1 for q in quarantined if q["family"] == f and q["reason"].startswith(r))
                                                for r in ("re-instantiated topology", "re-instantiated vertices")}}
                                         for f, n in sorted(fam_all.items(), key=lambda kv: str(kv[0]))},
               "dropped_mirror_inexact_by_family": {str(f): v for f, v in sorted(fam_mirror.items(), key=lambda kv: str(kv[0]))},
               "batch_unit_check": check, "batch_unit_values": units, "extent_tail": extent_tail_summary(all_lines),
               "seconds": round(time.time() - t0, 2), "workers": workers}
    (out / "harvest_summary.json").write_text(json.dumps(summary, indent=1))
    failed = {b: r for b, r in units.items() if r["status"] == "fail"}
    if failed and not selected_subset:   # D-019 point 2: the whole input directory is rejected (summary written first so the value is visible)
        raise UnitError(f"batch unit check failed for {sorted(failed)}: "
                        + "; ".join(f"{b} median {r['median_of_medians_mm']} mm" for b, r in sorted(failed.items()))
                        + f" outside {next(iter(failed.values()))['bounds_mm']} mm (x10 / x25.4 units_in_meter?)")
    return summary


def batch_unit_check(lines: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """D-019 point 2, per input directory (GCD batch; garments without a batch are grouped under their parent dir):
    median over garments of the per-garment median panel extent, with bounds and status."""
    groups: Dict[str, List[float]] = {}
    for d in lines:
        if "error" in d or d.get("median_extent_mm") is None:
            continue
        key = d.get("batch") or str(Path(d.get("dir") or ".").parent)
        groups.setdefault(key, []).append(float(d["median_extent_mm"]))
    return {k: batch_median_extent(v) for k, v in sorted(groups.items())}


def extent_tail_summary(lines: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """D-019 point 3: garments outside the D-018 median band, by family (for the type-bias check)."""
    ok = [d for d in lines if "error" not in d and d.get("median_extent_mm") is not None]
    tail = [d for d in ok if d.get("extent_tail")]
    fam_all: Dict[str, int] = {}
    fam_tail: Dict[str, int] = {}
    for d in ok:
        fam_all[str(d.get("family"))] = fam_all.get(str(d.get("family")), 0) + 1
    for d in tail:
        fam_tail[str(d.get("family"))] = fam_tail.get(str(d.get("family")), 0) + 1
    return {"n": len(tail), "n_garments": len(ok), "share": len(tail) / len(ok) if ok else float("nan"),
            "n_low": sum(1 for d in tail if d["median_extent_mm"] < EXTENT_TAIL_MIN_MM), "by_family": {
                f: {"n_tail": n, "n_garments": fam_all[f]} for f, n in sorted(fam_tail.items(), key=lambda kv: -kv[1])},
            "ids": [d["id"] for d in tail]}


def reflag_directory(out_dir: Union[str, Path]) -> Dict[str, Any]:
    """Re-apply the D-014 rules to an existing harvest (no re-run): drop mirrors already marked inexact on the program
    geometry (`meta.mirror_inexact` from harvest 0.2.0), re-derive `intent_uncertain` from the stored-geometry pair
    residual, re-run the vertex-deviation separating test and rewrite the index and summary quarantine lists."""
    out = Path(out_dir)
    lines = [json.loads(l) for l in (out / "harvest_index.jsonl").read_text().splitlines() if l.strip()]
    n_drop = n_unc = 0
    for d in lines:
        if "error" in d:
            continue
        p, g = Pattern.load(d["pattern_path"]), ConstraintGraph.load(d["constraints_path"])
        keep = []
        for c in g.constraints:
            if c.type == "mirror" and c.meta.get("mirror_inexact"):
                g.meta.setdefault("dropped_mirror_inexact", []).append(
                    {"id": c.id, "panel_a": c.args.get("panel_a"), "panel_b": c.args.get("panel_b"),
                     "program_residual_mm": c.meta.get("mirror_program_residual_mm")})
                continue
            if (g.meta.get("label_filter") is None and c.meta.get("intent_uncertain")
                    and "program_factor_unexplained" not in c.meta):
                c.meta["program_factor_unexplained"] = True        # harvest 0.2.0 before D-017 used intent_uncertain for this
            keep.append(c)
        n_drop += len(g.constraints) - len(keep)
        g.constraints[:] = keep
        n_unc += apply_label_noise_filter(p, g)
        if (d.get("reinstantiation") or {}).get("topology_equal") and (d.get("quarantined") or "").startswith("re-instantiated vertices"):
            d["quarantined"] = None                              # vertex-only re-runs are judged by the group test
            p.meta.pop("quarantined", None)
            g.meta.pop("quarantined", None)
        g.save(d["constraints_path"])
        p.save(d["pattern_path"])
        d["n_dropped_mirror_inexact"] = len(g.meta.get("dropped_mirror_inexact", []))
        d["n_intent_uncertain"] = g.meta.get("n_intent_uncertain", 0)
        d["n_program_mismatch_unexplained"] = g.meta.get("n_program_mismatch_unexplained", 0)
        d["counts"] = g.summary()
    (out / "harvest_index.jsonl").write_text("".join(json.dumps(d, default=str) + "\n" for d in lines))
    summ_path = out / "harvest_summary.json"
    summ = json.loads(summ_path.read_text()) if summ_path.exists() else {}
    quarantined = [{"id": d["id"], "reason": d["quarantined"], "family": d.get("family")} for d in lines if d.get("quarantined")]
    tests = _quarantine_from_tests(out, lines, quarantined)
    summ.update({"quarantined": quarantined, **tests,
                 "reflagged": {"rule": "D-014/D-015/D-020", "n_dropped_mirror_inexact": n_drop,
                               "n_intent_uncertain": n_unc,
                               "n_program_mismatch_unexplained": sum(d.get("n_program_mismatch_unexplained", 0)
                                                                     for d in lines if "error" not in d)}})
    summ_path.write_text(json.dumps(summ, indent=1, default=str))
    return summ["reflagged"] | {"n_quarantined": len(quarantined),
                                "misaligned": tests["misalignment_test"]["misaligned"]}
