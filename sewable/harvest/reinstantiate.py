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
import os
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from ..core.constraints import GATHER_MIN, ConstraintGraph, seam_relations_from_stitches
from ..core.pattern import Pattern, load_garmentcode
from . import HARVEST_VERSION
from .consistency import check_consistency
from .hooks import (HarvestRecorder, HarvestUnavailable, TARGETS, import_pygarment, install_hooks, resolve_target,
                    track_design, uninstall_hooks)

SPEC_GLOB = "*_specification.json"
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
    tmp = None
    install_hooks(rec, pyg)
    try:
        body_obj, tmp = _make_body(pyg, body)
        factory = resolve_target(pyg, "garment_factory")
        garment = factory(name, body_obj, track_design(design))
        pat_obj = garment.assembly()
        spec = getattr(pat_obj, TARGETS["_attrs"]["pattern_spec"], pat_obj)
    finally:
        uninstall_hooks()
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass
    spec = _plain(spec)
    pattern = load_garmentcode(spec, name=name)
    graph = rec.finalize(spec, pattern, fill_uncovered=fill_uncovered)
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


def body_id_for(gdir: Path, body: Dict[str, Any]) -> str:
    """'neutral' under default_body/, else an explicit id field, else a hash of the measurements."""
    if any(part in NEUTRAL_BODY_DIRS for part in gdir.parts):
        return NEUTRAL_BODY_ID
    for k in ("body_id", "id", "name"):
        if isinstance(body.get(k), str):
            return body[k]
    items = sorted((k, round(float(v), 3)) for k, v in body.items() if isinstance(v, (int, float)))
    return "b" + hashlib.sha1(json.dumps(items).encode()).hexdigest()[:12]


def garment_files(gdir: Path) -> Dict[str, Optional[Path]]:
    spec = sorted(gdir.glob(SPEC_GLOB))
    return {"spec": spec[0] if spec else None,
            "design": _first(gdir, DESIGN_GLOBS),
            "body": _first(gdir, BODY_GLOBS, exclude=("design",))}


def _compare(ref: Pattern, got: Pattern) -> Dict[str, Any]:
    out: Dict[str, Any] = {"panels_match": set(ref.panels) == set(got.panels),
                           "n_stitches": [len(ref.stitches), len(got.stitches)]}
    dev = 0.0
    for name in set(ref.panels) & set(got.panels):
        a, b = ref.panels[name].vertices, got.panels[name].vertices
        if a.shape != b.shape:
            out.setdefault("vertex_count_mismatch", []).append(name)
            continue
        dev = max(dev, float(np.abs(a - b).max()) if len(a) else 0.0)
    out["max_vertex_dev_mm"] = dev
    out["match"] = bool(out["panels_match"] and len(ref.stitches) == len(got.stitches)
                        and "vertex_count_mismatch" not in out and dev < 0.5)
    return out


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
    rec: Dict[str, Any] = {"id": f"{design_id}__{body_id}", "design_id": design_id, "body_id": body_id,
                           "dir": str(gdir), "backend": bname}
    stored = load_garmentcode(files["spec"], name=design_id)
    pattern = graph = None
    if pyg is not None and design:
        try:
            body_arg = body if bname == "fake" or files["body"] is None else files["body"]
            pattern, graph = harvest_design(design, body_arg, pygarment=pyg, name=design_id)
            rec["mode"] = "hooks"
            rec["reinstantiation"] = _compare(stored, pattern)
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
                     "harvest_mode": rec["mode"]})
    pattern.meta["body"] = body
    rec["consistency"] = check_consistency(pattern, graph, tol_mm=tol_mm)
    rec["pattern"], rec["graph"] = pattern, graph
    rec["seconds"] = round(time.time() - t0, 4)
    return rec


def _summary_line(rec: Dict[str, Any], paths: Dict[str, str]) -> Dict[str, Any]:
    c = rec.get("consistency", {})
    return {"id": rec["id"], "design_id": rec["design_id"], "body_id": rec["body_id"], "mode": rec.get("mode"),
            "backend": rec.get("backend"), "counts": rec["graph"].summary() if rec.get("graph") else {},
            "all_pass": c.get("all_pass"), "coverage": c.get("coverage"), "max_residual_mm": c.get("max_residual_mm"),
            "reinstantiation": rec.get("reinstantiation"), "hooks_error": rec.get("hooks_error"),
            "seconds": rec.get("seconds"), **paths}


def _job(args) -> Dict[str, Any]:
    gdir, backend, out_dir, tol = args
    try:
        rec = harvest_garment_dir(gdir, backend, tol)
    except Exception as exc:
        return {"id": Path(gdir).name, "dir": str(gdir), "error": f"{type(exc).__name__}: {exc}"}
    paths = {}
    if out_dir is not None:
        p = Path(out_dir) / f"{rec['id']}.pattern.json"
        q = Path(out_dir) / f"{rec['id']}.constraints.json"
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
                 tol_mm: float = 0.5) -> Iterator[Dict[str, Any]]:
    """Yield one summary line per garment folder (with '_pattern' / '_graph' JSON attached)."""
    dirs = find_garment_dirs(spec_dir)
    if workers <= 1 or not isinstance(pygarment, (str, type(None))):
        backend = pygarment if not isinstance(pygarment, str) else pygarment
        for d in dirs:
            yield _job((d, backend, out_dir, tol_mm))
        return
    name = _backend_name(pygarment)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for line in ex.map(_job, [(d, name, out_dir, tol_mm) for d in dirs], chunksize=8):
            yield line


def harvest_directory(spec_dir, out_dir, workers: int = 1, *, pygarment: Any = "auto",
                      tol_mm: float = 0.5) -> Dict[str, Any]:
    """Harvest every garment folder under `spec_dir`; write `<id>.pattern.json`, `<id>.constraints.json`,
    `harvest_index.jsonl` and `harvest_summary.json` into `out_dir`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n = n_err = 0
    modes: Dict[str, int] = {}
    counts: Dict[str, int] = {}
    n_pass = 0
    t0 = time.time()
    with open(out / "harvest_index.jsonl", "w") as idx:
        for line in iter_harvest(spec_dir, out, workers, pygarment=pygarment, tol_mm=tol_mm):
            line.pop("_pattern", None)
            line.pop("_graph", None)
            idx.write(json.dumps(line, default=str) + "\n")
            n += 1
            if "error" in line:
                n_err += 1
                continue
            modes[line["mode"]] = modes.get(line["mode"], 0) + 1
            n_pass += bool(line["all_pass"])
            for k, v in line["counts"].items():
                counts[k] = counts.get(k, 0) + v
    summary = {"harvest_version": HARVEST_VERSION, "spec_dir": str(spec_dir), "n_garments": n, "n_errors": n_err,
               "modes": modes, "constraint_counts": counts, "consistency_pass": n_pass,
               "seconds": round(time.time() - t0, 2), "workers": workers}
    (out / "harvest_summary.json").write_text(json.dumps(summary, indent=1))
    return summary
