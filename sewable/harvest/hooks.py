"""pygarment instrumentation: record program-level sewing relations as constraints.

How it works
------------
`install_hooks(recorder, pyg)` monkeypatches the pygarment entry points listed in `TARGETS` (the ONLY place
where real pygarment class / function / attribute names appear). While a garment program runs, the hooks
record *events* that hold references to pygarment objects (stitching rules, edge objects, panels). Nothing
is resolved to indices at that time, because later operations (dart insertion, interface matching,
projections) still split and replace edges. After the program has been assembled,
`HarvestRecorder.finalize(spec, pattern)` resolves every edge object to `(panel_name, spec_edge_index)` by
identity in the final panel edge sequences, translates spec indices to the indices of the CCW-normalised
`Pattern` produced by `load_garmentcode` (reusing `Panel.reverse`'s map), and emits typed constraints:

    stitching rule, equal ruffle            -> seam_equal(a, b)
    stitching rule, ruffle ratio r >= 1.10  -> gather(a = gathered side, b, r)
    stitching rule, 1 < r < 1.10            -> ease(a = long side, b, r_max = r - 1)  (flagged in meta)
    Panel.mirror (in-place, twin by name)   -> mirror(panel_a = twin, panel_b = mirrored, axis in a's frame)
    dart_shape + cut_into_edge              -> dart(leg1, leg2, apex = shared vertex of the legs)
    cut_corner (curve projection, Eq. 1)    -> upgrades the stitch on the projected edge to ease(r_max) when
                                               the projection declares ease, else seam_equal; a projection
                                               between edges that are not stitched becomes its own relation
    body-derived vertex coordinates         -> dimension(quantity = edge_length, value mm, expr mm-string)

Body measurements and design parameters are traced with `TrackedFloat` (a float subclass carrying an
expression string and the set of body / design leaves it depends on), which gives every constraint its
lineage (component, class, function, design parameter paths, body measurement names).

Every constraint gets provenance 'harvested' and id 'h:<n>'. Stitches of the final pattern that no hook
covered get a seam_equal with provenance 'derived' and id 'd:<n>' (reported in graph.meta, never hidden).
"""
from __future__ import annotations

import functools
import importlib
import math
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from ..core.constraints import Constraint, ConstraintGraph, Quantity, GATHER_MIN
from . import HARVEST_VERSION

# =============================================================================================
# TARGETS — the single table of real pygarment names. VERIFY every entry against the installed
# pygarment version (pip show pygarment; GarmentCode repo tag used to generate GCD v2).
# Paths are relative to the pygarment root module (or to the FakePygarment object in tests);
# entries with "absolute": True are tried relative first, then imported as absolute module paths
# (they live in the GarmentCode repo, not in the pygarment wheel; add the repo root to sys.path).
# =============================================================================================
TARGETS: Dict[str, Dict[str, Any]] = {
    # ---- registries / classes (not patched unless "kind" is a hook kind) ----------------------
    "component_base": {
        "path": "garmentcode.base.BaseComponent", "kind": "class",
        # VERIFY: common base of Panel and Component; used to find the emitting component on the stack.
    },
    "panel_init": {
        "path": "garmentcode.panel.Panel.__init__", "kind": "panel_init", "required": True,
        # VERIFY: Panel(name, label='') sets self.name; self.edges is the EdgeSequence that Panel.assembly()
        # serialises IN ORDER (spec edge i == i-th element of panel.edges). Registry of all panels.
    },
    # ---- seam relations ------------------------------------------------------------------------
    "stitch": {
        "path": "garmentcode.connector.StitchingRule.__init__", "kind": "stitch", "required": True,
        # VERIFY: StitchingRule(int1, int2, verbose=False) matches edge counts in __init__ (fraction-based
        # subdivision) so that after __init__ int1.edges[i] pairs with int2.edges[i] in assembly().
        # The pairing is checked against the spec stitch list at finalize (aligned or reversed).
    },
    # ---- symmetry --------------------------------------------------------------------------------
    "mirror": {
        "path": "garmentcode.panel.Panel.mirror", "kind": "mirror", "default_axis": [0, 1],
        # VERIFY: Panel.mirror(axis=[0, 1]) reflects the panel IN PLACE about the 2D axis through the panel
        # origin (default: local Y axis, x -> -x). Component.mirror must call Panel.mirror for each panel
        # (otherwise also patch Component.mirror). Twin panel found by left/right name swap
        # (MIRROR_NAME_PAIRS). VERIFY that Panel.assembly() does not re-centre vertices (else the axis
        # point needs the same offset; the consistency check will fail loudly if it does).
    },
    # ---- darts -----------------------------------------------------------------------------------
    "dart_shape": {
        "path": "garmentcode.edge_factory.EdgeSeqFactory.dart_shape", "kind": "dart_shape",
        # VERIFY: staticmethod dart_shape(width, side_len=None, depth=None) -> EdgeSequence of 2 legs.
    },
    "dart_insert": {
        "path": "garmentcode.operators.cut_into_edge", "kind": "dart_insert", "placed_index": 1,
        # VERIFY: cut_into_edge(target_shape, base_edge, offset=0, right=True, flip_target=False, tol=1e-2)
        # returns (new_edges, placed_target_edges, interface_edges); placed_index selects the inserted
        # (possibly copied) dart legs. Only shapes produced by dart_shape are treated as darts.
    },
    # ---- curve projection (GarmentCode Eq. 1) ----------------------------------------------------
    "projection": {
        "path": "garmentcode.operators.cut_corner", "kind": "projection", "dst_index": 0, "ease_kw": "ease",
        # VERIFY: cut_corner(target_shape, target_interface, verbose=False) returns
        # (new_edges, target_shape, new_interface); dst_index selects the edges created on the target panel.
        # pygarment has no ease argument: `ease_kw` is read when present (stub / patched programs);
        # otherwise the projection yields seam_equal.
    },
    # ---- body-derived parameters -----------------------------------------------------------------
    "from_verts": {
        "path": "garmentcode.edge_factory.EdgeSeqFactory.from_verts", "kind": "from_verts",
        # VERIFY: staticmethod from_verts(*verts, loop=False) -> EdgeSequence of straight edges between
        # consecutive vertices (closing edge when loop=True). Axis-aligned edges whose coordinates are
        # TrackedFloat yield dimension constraints.
    },
    "body_getitem": {
        "path": "garmentcode.params.BodyParametrizationBase.__getitem__", "kind": "body_getitem",
        # VERIFY: programs read measurements as body['waist'] (cm). Returned values become TrackedFloat.
    },
    # ---- program entry points (GarmentCode repo, not the pygarment wheel) -------------------------
    "garment_factory": {
        "path": "assets.garment_programs.meta_garment.MetaGarment", "kind": "class", "absolute": True,
        # VERIFY: MetaGarment(name, body, design) ; .assembly() -> pattern object with `.spec` dict.
    },
    "body_class": {
        "path": "assets.bodies.body_params.BodyParameters", "kind": "class", "absolute": True,
        # VERIFY: BodyParameters(param_file) loads a yaml with top-level key 'body' (cm).
    },
    # ---- attribute names read on pygarment objects ---------------------------------------------
    "_attrs": {
        "panel_name": "name", "panel_edges": "edges",
        "rule_int1": "int1", "rule_int2": "int2",
        "int_edges": "edges", "int_panels": "panel", "int_ruffle": "ruffle",
        "pattern_spec": "spec",
        "int_projecting_lengths": "projecting_lengths",
        # VERIFY: Interface.projecting_lengths() -> per-edge length / ruffle coeff (file units). StitchingRule.__init__
        # compares the two sums and (verbose only) warns above PROGRAM_WARN_TOL_MM; we recompute it per rule.
        # VERIFY: Interface.ruffle is either a number, a per-edge list, or (pygarment 2.x) a list of
        # {'coeff': r, 'sec': [start, end]} sections over the interface edges.
    },
}

# twin naming for in-place mirrors (left half constructed separately, then mirrored)
MIRROR_NAME_PAIRS: List[Tuple[str, str]] = [("left", "right"), ("Left", "Right"), ("l_", "r_"), ("_l", "_r")]
# emit dimension constraints only when the coordinate expression depends on a body measurement
DIMENSION_REQUIRE_BODY = True
# a recorded dimension whose final program edge length differs by more than this is stale (not emitted)
DIMENSION_STALE_TOL_MM = 0.05
# pygarment StitchingRule warns when the projected interface lengths differ by more than 0.3 file units (3 mm);
# the harvest records the signed difference per rule so residuals can be checked against the program's own warning
PROGRAM_WARN_TOL_MM = 3.0
# D-013: a program interface factor counts as declared when a design parameter in the stitch's lineage equals it
# (or its inverse) within this relative tolerance
PROGRAM_FACTOR_TOL = 0.005
# ruffle ratios within this of 1 are plain seams
RUFFLE_EPS = 1e-6

HOOK_KINDS = ("panel_init", "stitch", "mirror", "dart_shape", "dart_insert", "projection", "from_verts", "body_getitem")


class HarvestUnavailable(RuntimeError):
    """pygarment (or the GarmentCode program assets) cannot be imported."""


# =============================================================================================
# TrackedFloat: values that remember which body measurements / design parameters they came from
# =============================================================================================
def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _fmt(x: Any) -> str:
    if isinstance(x, TrackedFloat):
        return x.expr
    return format(float(x), ".10g")


class TrackedFloat(float):
    """A float carrying `expr` (python expression over `body.<name>` / `design.<a>.<b>`) and `terms`
    (frozenset of ('body', name) / ('design', 'a.b') leaves). Arithmetic with plain numbers keeps tracking;
    numpy conversion silently drops it (by design: tracking is best-effort lineage, not semantics)."""

    def __new__(cls, value: float, expr: str, terms: Iterable[Tuple[str, str]] = ()):
        obj = float.__new__(cls, float(value))
        obj.expr = expr
        obj.terms = frozenset(terms)
        return obj

    def __reduce__(self):
        return (TrackedFloat, (float(self), self.expr, tuple(self.terms)))

    def __deepcopy__(self, memo):
        return self

    def __copy__(self):
        return self

    def _bin(self, other, sym, fn, swap=False):
        if not _is_number(other):
            return NotImplemented
        a, b = (other, self) if swap else (self, other)
        val = fn(float(a), float(b))
        # light simplification: x + 0, x - 0, 0 - x, x * 1, x / 1
        if not isinstance(other, TrackedFloat):
            o = float(other)
            if swap and sym == "-" and o == 0.0:
                return -self
            if (sym in "+-" and o == 0.0 and not (swap and sym == "-")) or (sym in "*/" and o == 1.0 and not (swap and sym == "/")):
                return TrackedFloat(val, self.expr, self.terms)
        terms = self.terms | (other.terms if isinstance(other, TrackedFloat) else frozenset())
        return TrackedFloat(val, f"({_fmt(a)} {sym} {_fmt(b)})", terms)

    def __add__(self, o): return self._bin(o, "+", lambda a, b: a + b)
    def __radd__(self, o): return self._bin(o, "+", lambda a, b: a + b, swap=True)
    def __sub__(self, o): return self._bin(o, "-", lambda a, b: a - b)
    def __rsub__(self, o): return self._bin(o, "-", lambda a, b: a - b, swap=True)
    def __mul__(self, o): return self._bin(o, "*", lambda a, b: a * b)
    def __rmul__(self, o): return self._bin(o, "*", lambda a, b: a * b, swap=True)
    def __truediv__(self, o): return self._bin(o, "/", lambda a, b: a / b)
    def __rtruediv__(self, o): return self._bin(o, "/", lambda a, b: a / b, swap=True)
    def __pow__(self, o): return self._bin(o, "**", lambda a, b: a ** b)
    def __rpow__(self, o): return self._bin(o, "**", lambda a, b: a ** b, swap=True)

    def __neg__(self):
        e = self.expr
        if e.startswith("(-") and _strip_parens(e) != e:
            return TrackedFloat(-float(self), e[2:-1], self.terms)
        return TrackedFloat(-float(self), f"(-{e})", self.terms)

    def __pos__(self):
        return self

    def __repr__(self):
        return float.__repr__(self)


def _strip_parens(expr: str) -> str:
    while expr.startswith("(") and expr.endswith(")"):
        depth = 0
        for i, ch in enumerate(expr):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and i < len(expr) - 1:
                return expr
        expr = expr[1:-1]
    return expr


def _ident(name: str) -> bool:
    return name.isidentifier()


def body_expr(key: str) -> str:
    return f"body.{key}" if _ident(str(key)) else f"body[{str(key)!r}]"


def design_expr(path: Sequence[str]) -> str:
    if all(_ident(p) for p in path):
        return "design." + ".".join(path)
    return "design" + "".join(f"[{p!r}]" for p in path)


def track_design(design: Any, _path: Tuple[str, ...] = ()) -> Any:
    """Deep copy of a GarmentCode design dict whose numeric `{'v': value}` leaves are TrackedFloat."""
    if isinstance(design, dict):
        if "v" in design and not isinstance(design["v"], dict):
            out = dict(design)
            # integers are counts / indices in GarmentCode programs (range(n), list indexing): tracking them as a
            # float subclass raised "'TrackedFloat' object cannot be interpreted as an integer" on 14/200 GCD designs
            if _is_number(design["v"]) and not isinstance(design["v"], int):
                out["v"] = TrackedFloat(design["v"], design_expr(_path), {("design", ".".join(_path))})
            return out
        return {k: track_design(v, _path + (str(k),)) for k, v in design.items()}
    if isinstance(design, list):
        return [track_design(v, _path + (str(i),)) for i, v in enumerate(design)]
    return design


class _AttrView:
    """Attribute / item access over body and design dicts for `evaluate_expr`."""

    def __init__(self, d):
        self._d = d

    def _wrap(self, v):
        if isinstance(v, dict):
            if "v" in v and not isinstance(v["v"], dict):
                return float(v["v"])
            return _AttrView(v)
        return v

    def __getattr__(self, k):
        if k.startswith("__"):
            raise AttributeError(k)
        try:
            return self._wrap(self._d[k])
        except KeyError as exc:
            raise AttributeError(k) from exc

    def __getitem__(self, k):
        return self._wrap(self._d[k])


def evaluate_expr(expr: str, body: Dict[str, Any], design: Optional[Dict[str, Any]] = None) -> float:
    """Evaluate a harvested dimension expression for new body measurements / design parameters (cm in,
    the expression itself carries the unit scale). Used by solver edits of kind 'body'."""
    ns = {"body": _AttrView(body or {}), "design": _AttrView(design or {}), "__builtins__": {}}
    ns.update({"abs": abs, "min": min, "max": max, "sqrt": math.sqrt})
    return float(eval(expr, ns, {}))  # noqa: S307 - expressions are produced by this module


def _terms_of(*vals: Any) -> frozenset:
    out = frozenset()
    for v in vals:
        if isinstance(v, TrackedFloat):
            out |= v.terms
    return out


# =============================================================================================
# target resolution / patching
# =============================================================================================
_INSTALLED: List[Tuple[Any, str, Any, bool]] = []    # (owner, attr, original raw attribute, existed)
_ACTIVE: Optional["HarvestRecorder"] = None
_COMPONENT_BASE: Optional[type] = None


def _getattr_or_import(obj: Any, part: str) -> Any:
    try:
        return getattr(obj, part)
    except AttributeError:
        modname = getattr(obj, "__name__", None)
        if isinstance(obj, type(sys)) and modname:
            return importlib.import_module(f"{modname}.{part}")
        raise


def walk_path(root: Any, dotted: str) -> Tuple[Any, str, Any]:
    """Resolve 'a.b.C.meth' relative to `root`. Returns (owner, last name, value)."""
    owner, name, obj = None, "", root
    for part in dotted.split("."):
        owner, name = obj, part
        obj = _getattr_or_import(obj, part)
    return owner, name, obj


# Older GarmentCode checkouts (before the pygarment rename, e.g. 78243a8 of 2024-02-14, the last commit before
# GCD v2 batch generation) ship a flat `pypattern` package and `assets/body_measurments`. Selected with the
# environment variable SEWABLE_PYGARMENT_LAYOUT so that harvest worker processes inherit it.
LEGACY_LAYOUTS: Dict[str, Dict[str, Any]] = {
    "pypattern-2024": {"module": "pypattern", "strip": "garmentcode.",
                       "paths": {"body_class": "assets.body_measurments.body_params.BodyParameters"}},
}


def _layout() -> Optional[Dict[str, Any]]:
    import os
    name = os.environ.get("SEWABLE_PYGARMENT_LAYOUT")
    if not name:
        return None
    if name not in LEGACY_LAYOUTS:
        raise HarvestUnavailable(f"unknown SEWABLE_PYGARMENT_LAYOUT {name!r} (known: {sorted(LEGACY_LAYOUTS)})")
    return LEGACY_LAYOUTS[name]


def target_path(key: str) -> str:
    path = TARGETS[key]["path"]
    lay = _layout()
    if lay:
        path = lay["paths"].get(key, path)
        if path.startswith(lay["strip"]):
            path = path[len(lay["strip"]):]
    return path


def resolve_target(pyg: Any, key: str) -> Any:
    """Value of TARGETS[key] for the given pygarment root (FakePygarment in tests)."""
    spec = dict(TARGETS[key], path=target_path(key))
    try:
        return walk_path(pyg, spec["path"])[2]
    except (AttributeError, ImportError) as exc:
        if spec.get("absolute"):
            modpath, _, attr = spec["path"].rpartition(".")
            try:
                return getattr(importlib.import_module(modpath), attr)
            except (ImportError, AttributeError) as exc2:
                raise HarvestUnavailable(f"TARGETS[{key!r}] = {spec['path']} not importable "
                                         f"(is the GarmentCode repo on sys.path?): {exc2}") from exc2
        raise HarvestUnavailable(f"TARGETS[{key!r}] = {spec['path']} not found: {exc}") from exc


def import_pygarment():
    lay = _layout()
    if lay:
        try:
            return importlib.import_module(lay["module"])
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise HarvestUnavailable(f"legacy layout module {lay['module']} not importable") from exc
    try:
        import pygarment  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise HarvestUnavailable("pygarment is not installed (pip install pygarment); "
                                 "use the fallback (seam_relations_from_stitches) or FakePygarment") from exc
    return pygarment


def install_hooks(recorder: "HarvestRecorder", pygarment_module: Any = None, *, strict: bool = False) -> Dict[str, str]:
    """Monkeypatch the pygarment entry points in TARGETS and route events to `recorder`.

    Returns {target_key: 'ok' | 'missing: ...'}. With strict=True any missing hook target raises
    HarvestUnavailable; otherwise only targets marked "required" do.
    """
    global _ACTIVE, _COMPONENT_BASE
    if _INSTALLED:
        uninstall_hooks()
    pyg = pygarment_module if pygarment_module is not None else import_pygarment()
    report: Dict[str, str] = {}
    try:
        _COMPONENT_BASE = resolve_target(pyg, "component_base")
        report["component_base"] = "ok"
    except HarvestUnavailable as exc:
        _COMPONENT_BASE = None
        report["component_base"] = f"missing: {exc}"
    for key, spec in TARGETS.items():
        if key.startswith("_") or spec.get("kind") not in HOOK_KINDS:
            continue
        try:
            owner, name, _ = walk_path(pyg, target_path(key))
        except (AttributeError, ImportError) as exc:
            report[key] = f"missing: {exc}"
            if strict or spec.get("required"):
                uninstall_hooks()
                raise HarvestUnavailable(f"hook target {key} ({spec['path']}) not found: {exc}") from exc
            continue
        raw = owner.__dict__.get(name) if hasattr(owner, "__dict__") else None
        existed = raw is not None
        if raw is None:
            raw = getattr(owner, name)
        if isinstance(raw, staticmethod):
            new = staticmethod(_make_wrapper(key, spec, raw.__func__))
        elif isinstance(raw, classmethod):
            new = classmethod(_make_wrapper(key, spec, raw.__func__))
        else:
            new = _make_wrapper(key, spec, raw)
        setattr(owner, name, new)
        _INSTALLED.append((owner, name, raw, existed))
        report[key] = "ok"
        for alias in spec.get("aliases", ()):
            try:
                a_owner, a_name, a_val = walk_path(pyg, alias)
            except (AttributeError, ImportError):
                continue
            if a_val is raw or getattr(a_val, "__func__", None) is getattr(raw, "__func__", raw):
                setattr(a_owner, a_name, getattr(owner, name))
                _INSTALLED.append((a_owner, a_name, a_val, True))
    recorder.backend = getattr(pyg, "__name__", type(pyg).__name__)
    recorder.backend_version = str(getattr(pyg, "__version__", "unknown"))
    recorder.install_report = report
    _ACTIVE = recorder
    return report


def uninstall_hooks() -> None:
    """Restore every patched attribute (idempotent)."""
    global _ACTIVE
    while _INSTALLED:
        owner, name, raw, existed = _INSTALLED.pop()
        if existed:
            setattr(owner, name, raw)
        else:
            try:
                delattr(owner, name)
            except AttributeError:
                pass
    _ACTIVE = None


def hooks_installed() -> bool:
    return bool(_INSTALLED)


# =============================================================================================
# hook wrappers
# =============================================================================================
def _find_emitter(start: int = 3) -> Dict[str, Any]:
    f = sys._getframe(start)
    depth = 0
    while f is not None and depth < 40:
        if f.f_globals.get("__name__") != __name__:
            s = f.f_locals.get("self")
            if s is not None and _COMPONENT_BASE is not None and isinstance(s, _COMPONENT_BASE):
                return {"component": str(getattr(s, "name", "")), "class": type(s).__name__,
                        "function": f.f_code.co_name, "module": f.f_globals.get("__name__", "")}
        f = f.f_back
        depth += 1
    return {"component": None, "class": None, "function": None, "module": None}


def _lineage(kind: str, key: str, tracked: Iterable[Any] = ()) -> Dict[str, Any]:
    terms = _terms_of(*tracked)
    lin = {"hook": kind, "target": TARGETS[key]["path"]}
    lin.update(_find_emitter())
    lin["design_params"] = sorted(p for (k, p) in terms if k == "design")
    lin["body_measurements"] = sorted(p for (k, p) in terms if k == "body")
    return lin


def _make_wrapper(key: str, spec: Dict[str, Any], func: Callable) -> Callable:
    kind = spec["kind"]

    if kind == "body_getitem":
        @functools.wraps(func)
        def body_wrapper(self, item, *args, **kwargs):
            val = func(self, item, *args, **kwargs)
            if _ACTIVE is None or not _is_number(val):
                return val
            if isinstance(val, TrackedFloat):
                # programs write derived values into the body (SkirtLevels: body['waist'] = level_ruffle * length):
                # keep their expression and design terms instead of renaming them body.<item>
                out = TrackedFloat(val, val.expr, val.terms | {("body", str(item))})
            else:
                out = TrackedFloat(val, body_expr(item), {("body", str(item))})
            _ACTIVE.note_component_terms(_find_emitter(2), out.terms)
            return out
        body_wrapper.__sewable_hook__ = key
        return body_wrapper

    post = _POST[kind]

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        rec = _ACTIVE
        if rec is not None:
            try:
                post(rec, key, spec, args, kwargs, result)
            except Exception as exc:  # a hook must never break the garment program
                rec.hook_errors.append({"target": key, "error": f"{type(exc).__name__}: {exc}"})
        return result
    wrapper.__sewable_hook__ = key
    return wrapper


def _post_panel_init(rec, key, spec, args, kwargs, result):
    rec.register_panel(args[0])


def _post_stitch(rec, key, spec, args, kwargs, result):
    rule = args[0]
    A = TARGETS["_attrs"]
    tracked = []
    for side in (A["rule_int1"], A["rule_int2"]):
        intf = getattr(rule, side, None)
        if intf is not None:
            tracked.extend(_flatten_numbers(getattr(intf, A["int_ruffle"], 1.0)))
    rec.record("stitch", rule=rule, lineage=_lineage("stitch", key, tracked))


def _post_mirror(rec, key, spec, args, kwargs, result):
    panel = args[0]
    axis = kwargs.get("axis", args[1] if len(args) > 1 else spec.get("default_axis", [0, 1]))
    rec.record("mirror", panel=panel, axis=[float(a) for a in axis], lineage=_lineage("mirror", key))


def _post_dart_shape(rec, key, spec, args, kwargs, result):
    rec.dart_shapes[id(result)] = result


def _post_dart_insert(rec, key, spec, args, kwargs, result):
    target = args[0] if args else kwargs.get("target_shape")
    if target is None or id(target) not in rec.dart_shapes:
        return
    placed = list(result[spec.get("placed_index", 1)])
    rec.record("dart", legs=placed, lineage=_lineage("dart", key, list(args[1:]) + list(kwargs.values())))


def _post_projection(rec, key, spec, args, kwargs, result):
    target_shape = args[0] if args else kwargs.get("target_shape")
    dst = result[spec.get("dst_index", 0)]
    dst_edges = list(getattr(dst, TARGETS["_attrs"]["int_edges"], dst))
    ease = kwargs.get(spec.get("ease_kw", "ease"), 0.0) or 0.0
    rec.record("projection", src=list(target_shape), dst=dst_edges, ease=ease,
               lineage=_lineage("projection", key, [ease]))


def _post_from_verts(rec, key, spec, args, kwargs, result):
    verts = list(args)
    edges = list(result)
    n = len(verts)
    coords = []
    for v in verts:
        try:
            coords.extend([v[0], v[1]])
        except (TypeError, IndexError):
            pass
    rec.note_component_terms(_find_emitter(), _terms_of(*coords))
    for k, edge in enumerate(edges):
        if k + 1 > n:
            break
        p, q = verts[k], verts[(k + 1) % n]
        try:
            px, py, qx, qy = p[0], p[1], q[0], q[1]
        except (TypeError, IndexError):
            continue
        if float(px) == float(qx) and float(py) != float(qy):
            diff = qy - py
        elif float(py) == float(qy) and float(px) != float(qx):
            diff = qx - px
        else:
            continue
        if not isinstance(diff, TrackedFloat):
            continue
        if float(diff) < 0:
            diff = -diff
        has_body = any(t[0] == "body" for t in diff.terms)
        if DIMENSION_REQUIRE_BODY and not has_body:
            continue
        rec.record("dimension", edge=edge, value=float(diff), expr=_strip_parens(diff.expr),
                   lineage=_lineage("dimension", key, [diff]))


_POST = {"panel_init": _post_panel_init, "stitch": _post_stitch, "mirror": _post_mirror,
         "dart_shape": _post_dart_shape, "dart_insert": _post_dart_insert, "projection": _post_projection,
         "from_verts": _post_from_verts}


def _flatten_numbers(x: Any) -> List[Any]:
    if _is_number(x):
        return [x]
    if isinstance(x, dict):
        return [v for v in x.values() if _is_number(v)]
    if isinstance(x, (list, tuple)):
        out = []
        for v in x:
            out.extend(_flatten_numbers(v))
        return out
    return []


def ruffle_per_edge(intf: Any, n: int) -> Tuple[List[Any], bool]:
    """Per-edge ruffle coefficients of a pygarment Interface (number | list | [{'coeff', 'sec'}])."""
    r = getattr(intf, TARGETS["_attrs"]["int_ruffle"], 1.0)
    if _is_number(r):
        return [r] * n, True
    if isinstance(r, (list, tuple)):
        if r and all(isinstance(s, dict) for s in r):
            out: List[Any] = [1.0] * n
            for s in r:
                a, b = s.get("sec", [0, n])
                for k in range(int(a), min(int(b), n)):
                    out[k] = s.get("coeff", 1.0)
            return out, True
        if len(r) == n and all(_is_number(v) for v in r):
            return list(r), True
    return [1.0] * n, False


# =============================================================================================
# edge identity -> final (panel, edge) resolution
# =============================================================================================
def spec_to_final_edge_maps(pattern) -> Dict[str, Dict[int, int]]:
    """{panel: {spec_edge_index: final_edge_index}} for a Pattern produced by load_garmentcode.
    Panels reversed during CW->CCW normalisation use Panel.reverse's own map (computed on a copy)."""
    out: Dict[str, Dict[int, int]] = {}
    for name, panel in pattern.panels.items():
        n = panel.n_edges()
        if panel.meta.get("reversed"):
            out[name] = panel.copy().reverse()     # reversal map depends only on the edge count
        else:
            out[name] = {i: i for i in range(n)}
    return out


def final_edge_index(pattern, panel: str, spec_index: int) -> int:
    return spec_to_final_edge_maps(pattern)[panel][int(spec_index)]


def tree_panels(root: Any, max_depth: int = 64) -> List[Any]:
    """Panels reachable from an assembled garment object: Component.subs and component-valued attributes, the
    same traversal as pygarment `Component._get_subcomponents`. Needed because programs deep-copy panels
    (`copy.deepcopy`, `distribute`, mirrored halves): copies never run `Panel.__init__`, so the panel_init registry
    misses them (pilot: 186 'stitched edge not found' events on GodetSkirt / SkirtManyPanels, 32 mirrors without
    twin)."""
    A = TARGETS["_attrs"]
    out: List[Any] = []
    seen: set = set()

    def is_component(v: Any) -> bool:
        return hasattr(v, "assembly") and hasattr(v, A["panel_name"]) and not isinstance(v, type)

    def visit(obj: Any, depth: int) -> None:
        if id(obj) in seen or depth > max_depth:
            return
        seen.add(id(obj))
        if not hasattr(obj, "subs") and hasattr(obj, A["panel_edges"]):   # Panel: a leaf with an edge sequence
            out.append(obj)
            return
        kids = list(getattr(obj, "subs", None) or [])
        try:
            attrs = list(vars(obj).values())
        except TypeError:
            attrs = []
        kids += [v for v in attrs if is_component(v)]
        for k in kids:
            if is_component(k):
                visit(k, depth + 1)

    visit(root, 0)
    return out


def _projected_factor(i1: Any, i2: Any) -> Optional[float]:
    """l1 / l2 of the two interfaces' projected lengths (None when unavailable)."""
    A = TARGETS["_attrs"]
    try:
        l1 = float(sum(getattr(i1, A["int_projecting_lengths"])()))
        l2 = float(sum(getattr(i2, A["int_projecting_lengths"])()))
    except Exception:  # noqa: BLE001
        return None
    return l1 / l2 if l2 > 0 else None


def _program_mismatch(i1: Any, i2: Any, scale: float) -> Optional[float]:
    """Signed difference (mm) of the two interfaces' projected lengths (sum of edge length / ruffle coefficient),
    the quantity pygarment's StitchingRule checks. None when the interface does not expose it (stub)."""
    A = TARGETS["_attrs"]
    try:
        l1 = float(sum(getattr(i1, A["int_projecting_lengths"])()))
        l2 = float(sum(getattr(i2, A["int_projecting_lengths"])()))
    except Exception:  # noqa: BLE001 - optional diagnostic, never fatal
        return None
    return (l1 - l2) * scale


def tree_ancestors(root: Any, max_depth: int = 64) -> Dict[str, List[str]]:
    """{panel name: names of the components between the garment root (excluded) and the panel}. A program often reads
    the design / body values that size a panel in the parent component's __init__ (SkirtLevels -> level skirt), so the
    panel's lineage includes its ancestors; the root is left out because it reads parameters for every part."""
    A = TARGETS["_attrs"]
    out: Dict[str, List[str]] = {}
    seen: set = set()

    def is_component(v: Any) -> bool:
        return hasattr(v, "assembly") and hasattr(v, A["panel_name"]) and not isinstance(v, type)

    def visit(obj: Any, chain: List[str], depth: int) -> None:
        if id(obj) in seen or depth > max_depth:
            return
        seen.add(id(obj))
        if not hasattr(obj, "subs") and hasattr(obj, A["panel_edges"]):
            out.setdefault(str(getattr(obj, A["panel_name"], "")), []).extend(chain)
            return
        here = chain + [str(getattr(obj, A["panel_name"], ""))] if depth > 0 else chain
        kids = list(getattr(obj, "subs", None) or [])
        try:
            kids += [v for v in vars(obj).values() if is_component(v)]
        except TypeError:
            pass
        for k in kids:
            if is_component(k):
                visit(k, here, depth + 1)

    visit(root, [], 0)
    return out


class EdgeResolver:
    """Translate pygarment edge objects to (panel_name, final_edge_index) of the CCW Pattern.

    Built AFTER the garment program has run and been assembled: identity lookup of each edge object in the
    final `panel.edges` sequences of every registered panel that appears in the spec.
    """

    def __init__(self, panels: Iterable[Any], spec: Dict[str, Any], pattern):
        A = TARGETS["_attrs"]
        pat = spec["pattern"] if "pattern" in spec else spec
        spec_panels = pat["panels"]
        self.problems: List[str] = []
        self.obj_map: Dict[int, Tuple[str, int]] = {}
        self.panel_objs: Dict[str, Any] = {}
        for panel in panels:
            name = getattr(panel, A["panel_name"], None)
            if name not in spec_panels:
                continue
            if name in self.panel_objs and self.panel_objs[name] is not panel:
                # expected when a registered original was deep-copied under the same name: the assembled-tree
                # panel comes last and wins (see tree_panels)
                self.problems.append(f"two panel objects named {name}; keeping the last registered")
            self.panel_objs[name] = panel
        for name, panel in self.panel_objs.items():
            edges = list(getattr(panel, A["panel_edges"]))
            if len(edges) != len(spec_panels[name]["edges"]):
                self.problems.append(f"panel {name}: {len(edges)} program edges vs {len(spec_panels[name]['edges'])} in spec")
                continue
            for i, e in enumerate(edges):
                self.obj_map[id(e)] = (name, i)
        self.maps = spec_to_final_edge_maps(pattern)
        props = spec.get("properties", pat.get("properties", {})) or {}
        self.scale = 1000.0 / float(props.get("units_in_meter", 100))
        self.spec_stitches = set()
        for sj in pat.get("stitches", []):
            if len(sj) == 2:
                self.spec_stitches.add(frozenset({(sj[0]["panel"], int(sj[0]["edge"])), (sj[1]["panel"], int(sj[1]["edge"]))}))

    def spec_ref(self, edge: Any) -> Optional[Tuple[str, int]]:
        return self.obj_map.get(id(edge))

    def to_final(self, ref: Tuple[str, int]) -> Tuple[str, int]:
        return (ref[0], self.maps[ref[0]][ref[1]])

    def resolve(self, edge: Any) -> Optional[Tuple[str, int]]:
        r = self.spec_ref(edge)
        return None if r is None else self.to_final(r)


# =============================================================================================
# recorder
# =============================================================================================
_SEAM_TYPES = ("seam_equal", "ease", "gather")
_STITCH_TYPE = {"seam_equal": "plain", "ease": "ease", "gather": "gather"}


class HarvestRecorder:
    """Collects hook events during one garment program run and turns them into a ConstraintGraph.

    Attributes after `finalize`: `constraints` (list of Constraint, provenance 'harvested', ids 'h:<n>'),
    `graph`, `unresolved` (events that could not be mapped onto the final pattern), `dropped`.
    """

    def __init__(self):
        self.events: List[Dict[str, Any]] = []
        self.panels: List[Any] = []
        self.dart_shapes: Dict[int, Any] = {}
        self.hook_errors: List[Dict[str, str]] = []
        self.constraints: List[Constraint] = []
        self.unresolved: List[Dict[str, Any]] = []
        self.dropped: List[Dict[str, Any]] = []
        self.graph: Optional[ConstraintGraph] = None
        self.backend = "unknown"
        self.backend_version = "unknown"
        self.install_report: Dict[str, str] = {}
        # D-013: design/body terms each emitting component (by name) read while building its geometry, and the
        # design leaf values (path -> value) used to evaluate candidate program factors
        self.component_terms: Dict[str, set] = {}
        self.design_values: Dict[str, float] = {}
        self.ancestors: Dict[str, List[str]] = {}       # panel name -> ancestor component names (tree_ancestors)
        self._n = 0
        self._nd = 0

    # ---- recording (called by hooks) -----------------------------------------------------------
    def record(self, kind: str, **payload) -> None:
        payload["kind"] = kind
        payload["seq"] = len(self.events)
        self.events.append(payload)

    def register_panel(self, panel: Any) -> None:
        self.panels.append(panel)

    def note_component_terms(self, emitter: Dict[str, Any], terms: Iterable[Tuple[str, str]]) -> None:
        name = emitter.get("component")
        if name and terms:
            self.component_terms.setdefault(str(name), set()).update(terms)

    def _interface_params(self, intfs: Sequence[Any], extra: Iterable[str]) -> List[str]:
        """Design parameters in the lineage of the panels on either side of a stitch (left/right twins included,
        because mirrored halves are deep copies built under the other side's name), plus the rule's own."""
        A = TARGETS["_attrs"]
        names = set()
        for intf in intfs:
            for p in list(getattr(intf, A["int_panels"], []) or []):
                n = str(getattr(p, A["panel_name"], ""))
                names.add(n)
                for x, y in MIRROR_NAME_PAIRS:
                    for u, v in ((x, y), (y, x)):
                        if u in n:
                            names.add(n.replace(u, v, 1))
        for n in list(names):
            names |= set(self.ancestors.get(n, ()))
        out = set(extra)
        for n in names:
            out |= {p for (k, p) in self.component_terms.get(n, ()) if k == "design"}
        return sorted(out)

    def _explain_factor(self, factor: float, params: Sequence[str]) -> Optional[Tuple[float, str, str]]:
        """D-013: the interface length factor l1/l2 counts as declared by the program only if a design parameter in
        the stitch's lineage equals it (or its inverse) within PROGRAM_FACTOR_TOL. Returns (declared factor,
        expression, parameter) or None. The declared value, not the measured factor, enters the relation."""
        best = None
        for p in params:
            v = self.design_values.get(p)
            if v is None or v <= 0 or abs(v - 1.0) < 1e-9:
                continue
            for val, expr in ((v, f"design.{p}"), (1.0 / v, f"1 / design.{p}")):
                err = abs(factor / val - 1.0)
                if err <= PROGRAM_FACTOR_TOL and (best is None or err < best[0]):
                    best = (err, val, expr, p)
        return None if best is None else best[1:]

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for e in self.events:
            out[e["kind"]] = out.get(e["kind"], 0) + 1
        return out

    # ---- constraint emission -------------------------------------------------------------------
    def _emit(self, ctype: str, args: Dict[str, Any], lineage: Dict[str, Any], provenance: str = "harvested",
              soft: bool = False, **meta) -> Constraint:
        if provenance == "harvested":
            cid = f"h:{self._n}"
            self._n += 1
        else:
            cid = f"d:{self._nd}"
            self._nd += 1
        c = Constraint(ctype, args, provenance, soft=soft, id=cid, meta={"lineage": lineage, **meta})
        c.validate()
        self.constraints.append(c)
        return c

    def _unresolved(self, ev: Dict[str, Any], why: str) -> None:
        self.unresolved.append({"kind": ev["kind"], "seq": ev["seq"], "reason": why,
                                "component": ev.get("lineage", {}).get("component"),
                                "class": ev.get("lineage", {}).get("class")})

    # ---- finalize ----------------------------------------------------------------------------
    def finalize(self, spec: Dict[str, Any], pattern, *, fill_uncovered: bool = True,
                 set_stitch_intent: bool = True, tree: Optional[Sequence[Any]] = None) -> ConstraintGraph:
        """Resolve recorded events against the assembled spec and the CCW-normalised Pattern. `tree`: panels of the
        assembled garment (`tree_panels(garment)`); they take precedence over the Panel.__init__ registry, which
        misses deep-copied panels."""
        self.constraints, self.unresolved, self.dropped = [], [], []
        self._n = self._nd = 0
        props = spec.get("properties", (spec.get("pattern") or {}).get("properties", {})) or {}
        scale = 1000.0 / float(props.get("units_in_meter", 100))
        res = EdgeResolver(list(self.panels) + list(tree or []), spec, pattern)
        stitch_index = {frozenset({tuple(s.a), tuple(s.b)}): k for k, s in enumerate(pattern.stitches)}

        seams = self._seam_candidates(res, stitch_index)
        self._apply_projections(res, seams, stitch_index)
        used: Dict[Tuple[str, int], str] = {}
        stitch_rel: Dict[int, Constraint] = {}
        # stitch-backed relations first, then standalone projections
        for cand in sorted(seams.values(), key=lambda c: (c["stitch"] is None, c["order"])):
            refs = (cand["a"], cand["b"])
            clash = [r for r in refs if r in used]
            if clash:
                self.dropped.append({"reason": "edge already in a seam relation", "edges": [list(r) for r in refs],
                                     "other": [used[r] for r in clash], "sources": cand["sources"]})
                continue
            meta = {"sources": cand["sources"]}
            if cand["stitch"] is not None:
                meta["stitch"] = cand["stitch"]
            else:
                meta["not_a_stitch"] = True
            meta.update(cand.get("meta", {}))
            if cand["type"] == "gather":
                args = {"a": cand["a"], "b": cand["b"], "r": float(cand["r"])}
            elif cand["type"] == "ease":
                args = {"a": cand["a"], "b": cand["b"], "r_max": float(cand["r_max"])}
            else:
                args = {"a": cand["a"], "b": cand["b"]}
            c = self._emit(cand["type"], args, cand["lineage"], **meta)
            for r in refs:
                used[r] = c.id
            if cand["stitch"] is not None:
                stitch_rel[cand["stitch"]] = c

        self._emit_mirrors(res)
        self._emit_darts(res, pattern)
        quantities = self._emit_dimensions(res, scale)

        uncovered = []
        for k, s in enumerate(pattern.stitches):
            if k in stitch_rel:
                continue
            uncovered.append(k)
            if fill_uncovered and tuple(s.a) not in used and tuple(s.b) not in used:
                c = self._emit("seam_equal", {"a": tuple(s.a), "b": tuple(s.b)}, {"hook": None},
                               provenance="derived", stitch=k, reason="stitch not covered by any hook; plain by default",
                               intent_missing=True)
                stitch_rel[k] = c
                used[tuple(s.a)] = used[tuple(s.b)] = c.id

        if set_stitch_intent:
            for k, c in stitch_rel.items():
                s = pattern.stitches[k]
                if c.provenance == "harvested":
                    s.type = _STITCH_TYPE[c.type]
                    s.intent_source = "program"
                s.meta["constraint"] = c.id
                if c.type == "gather":
                    s.meta["ratio"] = c.args["r"]
                elif c.type == "ease":
                    s.meta["r_max"] = c.args["r_max"]

        g = ConstraintGraph(meta={
            "source": "harvest", "mode": "hooks", "harvest_version": HARVEST_VERSION,
            "backend": self.backend, "backend_version": self.backend_version,
            "units_scale_to_mm": scale, "events": self.counts(),
            "uncovered_stitches": uncovered, "unresolved": self.unresolved, "dropped": self.dropped,
            "resolver_problems": res.problems, "hook_errors": self.hook_errors,
            "install_report": self.install_report})
        g.quantities.update(quantities)
        for c in self.constraints:
            g.add(c)
        g.meta["counts"] = g.summary()
        self.graph = g
        return g

    # ---- seam relations ---------------------------------------------------------------------
    def _seam_candidates(self, res: EdgeResolver, stitch_index) -> Dict[frozenset, Dict[str, Any]]:
        A = TARGETS["_attrs"]
        out: Dict[frozenset, Dict[str, Any]] = {}
        order = 0
        for ev in self.events:
            if ev["kind"] != "stitch":
                continue
            rule = ev["rule"]
            i1, i2 = getattr(rule, A["rule_int1"]), getattr(rule, A["rule_int2"])
            e1, e2 = list(getattr(i1, A["int_edges"])), list(getattr(i2, A["int_edges"]))
            if len(e1) != len(e2):
                self._unresolved(ev, f"interface edge counts differ ({len(e1)} vs {len(e2)})")
                continue
            r1, ok1 = ruffle_per_edge(i1, len(e1))
            r2, ok2 = ruffle_per_edge(i2, len(e2))
            s1 = [res.spec_ref(e) for e in e1]
            s2 = [res.spec_ref(e) for e in e2]
            if any(r is None for r in s1 + s2):
                self._unresolved(ev, "stitched edge not found in final panels")
                continue
            n = len(s1)
            aligned = [(k, k) for k in range(n)]
            rev = [(k, n - 1 - k) for k in range(n)]
            in_spec = lambda pairs: all(frozenset({s1[i], s2[j]}) in res.spec_stitches for i, j in pairs)
            pairing, pairs = "aligned", aligned
            if not in_spec(aligned) and in_spec(rev):
                pairing, pairs = "reversed", rev
            mismatch = _program_mismatch(i1, i2, res.scale)
            factor = explained = None
            if mismatch is not None and abs(mismatch) > PROGRAM_WARN_TOL_MM:
                # D-013: pygarment pairs edges by projected-length FRACTION, so pair ratio = (r1 / r2) * l1 / l2.
                # The program declares that factor only if a design parameter in the stitch's lineage equals it.
                factor = _projected_factor(i1, i2)
                if factor is not None:
                    explained = self._explain_factor(factor, self._interface_params((i1, i2), ev["lineage"]["design_params"]))
            for i, j in pairs:
                a, b = res.to_final(s1[i]), res.to_final(s2[j])
                ratio = r1[i] / r2[j] if float(r2[j]) != 0 else r1[i]
                lin = dict(ev["lineage"])
                lin["design_params"] = sorted(set(lin["design_params"]) | {p for (k_, p) in _terms_of(r1[i], r2[j]) if k_ == "design"})
                meta: Dict[str, Any] = {"pairing": pairing, "rule_seq": ev["seq"]}
                if mismatch is not None:
                    meta["program_mismatch_mm"] = mismatch
                    meta["program_warning"] = abs(mismatch) > PROGRAM_WARN_TOL_MM
                if explained is not None:
                    ratio = ratio * explained[0]
                    lin["design_params"] = sorted(set(lin["design_params"]) | {explained[2]})
                    meta.update(declared_via="program_geometry", program_factor=explained[0],
                                program_factor_expr=explained[1], program_factor_measured=factor)
                elif mismatch is not None and abs(mismatch) > PROGRAM_WARN_TOL_MM:
                    # the program sews proportionally but nothing in its lineage declares the factor: keep the
                    # literal declaration (never relabel from the measured ratio). Whether the pair is noisy enough
                    # to leave the training targets is decided on the stored geometry (D-014, reinstantiate)
                    meta["program_factor_unexplained"] = True
                if not (ok1 and ok2):
                    meta["ruffle_unparsed"] = True
                key = frozenset({a, b})
                cand = {"a": a, "b": b, "type": "seam_equal", "lineage": lin, "order": order,
                        "stitch": stitch_index.get(key), "sources": ["stitch"], "meta": meta}
                order += 1
                rf = float(ratio)
                if abs(rf - 1.0) > RUFFLE_EPS:
                    if rf < 1.0:
                        cand["a"], cand["b"], rf = b, a, 1.0 / rf
                    if rf >= 1.0 + GATHER_MIN - 1e-9:
                        cand.update(type="gather", r=rf)
                    else:
                        cand.update(type="ease", r_max=rf - 1.0)
                        meta["ruffle_below_gather_min"] = rf
                    meta["ruffle"] = [float(r1[i]), float(r2[j])]
                if key in out:
                    self.dropped.append({"reason": "duplicate stitching rule", "edges": [list(a), list(b)]})
                    continue
                if cand["stitch"] is None:
                    meta["not_in_spec_stitches"] = True
                out[key] = cand
        return out

    def _apply_projections(self, res: EdgeResolver, seams, stitch_index) -> None:
        by_edge: Dict[Tuple[str, int], frozenset] = {}
        for key, c in seams.items():
            for r in (c["a"], c["b"]):
                by_edge[r] = key
        order = 10 ** 6
        for ev in self.events:
            if ev["kind"] != "projection":
                continue
            ease = float(ev["ease"] or 0.0)
            src = [res.resolve(e) for e in ev["src"]]
            dst = [res.resolve(e) for e in ev["dst"]]
            if any(d is None for d in dst):
                self._unresolved(ev, "projected edges not found in final panels")
                continue
            lin = ev["lineage"]
            handled = False
            for d in dst:
                key = by_edge.get(d)
                if key is None:
                    continue
                cand = seams[key]
                partner = cand["b"] if cand["a"] == d else cand["a"]
                handled = True
                cand["sources"].append("projection")
                merged = dict(cand["lineage"])
                for k in ("design_params", "body_measurements"):
                    merged[k] = sorted(set(merged.get(k, [])) | set(lin.get(k, [])))
                merged["projection"] = lin
                cand["lineage"] = merged
                if cand["type"] == "gather":
                    continue      # declared gather wins over the projection's ease
                if ease > 0.0:
                    cand.update(type="ease", a=partner, b=d, r_max=ease)
            if handled:
                continue
            # projection between edges that are not stitched -> standalone relation
            if len(dst) == 1 and len(src) == 1 and src[0] is not None:
                a, b = src[0], dst[0]
                if a in by_edge or b in by_edge:
                    self.dropped.append({"reason": "projection edge already in a stitch", "edges": [list(a), list(b)]})
                    continue
                key = frozenset({a, b})
                cand = {"a": a, "b": b, "type": "ease" if ease > 0 else "seam_equal", "lineage": lin,
                        "order": order, "stitch": stitch_index.get(key), "sources": ["projection"], "meta": {}}
                if ease > 0:
                    cand["r_max"] = ease
                order += 1
                seams[key] = cand
                by_edge[a] = by_edge[b] = key
            else:
                self._unresolved(ev, "composite projection (several edges) without a covering stitch")

    # ---- mirror / dart / dimension ------------------------------------------------------------
    def _emit_mirrors(self, res: EdgeResolver) -> None:
        parity: Dict[int, int] = {}
        last: Dict[int, Dict[str, Any]] = {}
        for ev in self.events:
            if ev["kind"] == "mirror":
                parity[id(ev["panel"])] = parity.get(id(ev["panel"]), 0) + 1
                last[id(ev["panel"])] = ev
        A = TARGETS["_attrs"]
        names = res.panel_objs
        mirrored = {getattr(ev["panel"], A["panel_name"]): ev for pid, ev in last.items() if parity[pid] % 2 == 1}
        done = set()
        for name_b, ev in mirrored.items():
            if name_b not in names or names[name_b] is not ev["panel"]:
                self._unresolved(ev, f"mirrored panel {name_b} not in the final pattern")
                continue
            twin, method = None, None
            for x, y in MIRROR_NAME_PAIRS:
                for u, v in ((x, y), (y, x)):
                    if u in name_b:
                        cand = name_b.replace(u, v, 1)
                        if cand in names and cand not in mirrored:
                            twin, method = cand, "name_swap"
                            break
                if twin:
                    break
            if twin is None:
                same = [n for n, p in names.items() if n not in mirrored and type(p) is type(ev["panel"])
                        and len(list(getattr(p, A["panel_edges"]))) == len(list(getattr(ev["panel"], A["panel_edges"])))]
                if len(same) == 1:
                    twin, method = same[0], "unique_class"
            if twin is None:
                self._unresolved(ev, f"no twin found for mirrored panel {name_b}")
                continue
            if (twin, name_b) in done:
                continue
            done.add((twin, name_b))
            axis = ev["axis"]
            self._emit("mirror", {"panel_a": twin, "panel_b": name_b,
                                  "axis": {"point": [0.0, 0.0], "dir": [float(axis[0]), float(axis[1])]}},
                       ev["lineage"], pairing=method)

    def _emit_darts(self, res: EdgeResolver, pattern) -> None:
        for ev in self.events:
            if ev["kind"] != "dart":
                continue
            legs = ev["legs"]
            if len(legs) != 2:
                self._unresolved(ev, f"dart shape with {len(legs)} edges")
                continue
            l1, l2 = res.resolve(legs[0]), res.resolve(legs[1])
            if l1 is None or l2 is None:
                self._unresolved(ev, "dart legs not found in final panels")
                continue
            if l1[0] != l2[0]:
                self._unresolved(ev, "dart legs on different panels")
                continue
            p = pattern.panels[l1[0]]
            common = set(p.endpoints[l1[1]]) & set(p.endpoints[l2[1]])
            if len(common) != 1:
                self._unresolved(ev, "dart legs do not share exactly one vertex")
                continue
            self._emit("dart", {"leg1": l1, "leg2": l2, "apex": (l1[0], int(common.pop()))}, ev["lineage"])

    def _emit_dimensions(self, res: EdgeResolver, scale: float) -> Dict[str, Quantity]:
        quantities: Dict[str, Quantity] = {}
        for ev in self.events:
            if ev["kind"] != "dimension":
                continue
            ref = res.resolve(ev["edge"])
            if ref is None:
                self._unresolved(ev, "edge replaced or split after construction")
                continue
            qname = f"len:{ref[0]}:{ref[1]}"
            if qname in quantities:
                continue
            # the edge object survives but the program may still move its vertices (extend / projection / ruffle):
            # a dimension is a program relation only if it holds on the FINAL program edge (pilot: 28 of 667
            # dimensions were stale, up to 158 mm)
            try:
                final_len = float(ev["edge"].length()) * scale
            except Exception:  # noqa: BLE001 - stub edges without length()
                final_len = None
            if final_len is not None and abs(final_len - float(ev["value"]) * scale) > DIMENSION_STALE_TOL_MM:
                self._unresolved(ev, f"edge length changed after construction ({float(ev['value']) * scale:.1f} -> "
                                     f"{final_len:.1f} mm)")
                continue
            quantities[qname] = Quantity(qname, "edge_length", [ref])
            expr_mm = f"{scale:g} * ({ev['expr']})" if scale != 1.0 else ev["expr"]
            self._emit("dimension", {"quantity": qname, "value": float(ev["value"]) * scale, "expr": expr_mm},
                       ev["lineage"], soft=True, expr_units="mm", program_expr=ev["expr"])
        return quantities
