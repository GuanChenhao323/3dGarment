"""Synthetic (pattern, constraint graph) cases for solver tests and the edit benchmark.

`sewable.core.synth.bodice_with_sleeves` is not sewable as built: when the requested sleeve-cap length is
below the cap chord, `_quad_with_length` returns a straight cap whose length is the chord (about 51 mm longer
than the armhole with the default parameters; see docs/CORE_CHANGE_REQUESTS.md). The cases below therefore
pre-solve the raw fixture once against its full graph (unbounded move budget, deterministic) so that every
case starts from a pattern on which all declared relations hold; tests then inject defects into that.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from typing import Dict, List, Tuple

import numpy as np

from ..core.constraints import Constraint, ConstraintGraph, Quantity
from ..core.geometry import Line, QuadBezier
from ..core.pattern import Panel, Pattern
from ..core.synth import bodice_with_sleeves, gathered_skirt
from .engine import SolverConfig
from .variables import make_mirrored_panel

MEASUREMENTS = {"waist": 900.0, "wrist": 180.0}


def _graph_from_stitches(p: Pattern, ease_r_max: float = 0.03, ease_long: Dict[int, str] = None) -> ConstraintGraph:
    """Seam relations from the declared stitch intent (never from measured ratios); ids 'h:<n>'."""
    g = ConstraintGraph(meta={"source": "synthetic", "measurements": dict(MEASUREMENTS)})
    for k, s in enumerate(p.stitches):
        a, b = tuple(s.a), tuple(s.b)
        if s.type == "ease":
            long_side = (ease_long or {}).get(k, "a")
            if long_side == "b":
                a, b = b, a
            c = Constraint("ease", {"a": a, "b": b, "r_max": ease_r_max}, "harvested")
        elif s.type == "gather":
            c = Constraint("gather", {"a": a, "b": b, "r": float(s.meta["ratio"])}, "harvested")
        else:
            c = Constraint("seam_equal", {"a": a, "b": b}, "harvested")
        c.id = f"h:{k}"
        c.meta["stitch"] = k
        g.add(c)
    return g


def _add_dim(g: ConstraintGraph, name: str, kind: str, refs, value: float, expr: str = None, soft: bool = False,
             prov: str = "harvested") -> Constraint:
    g.quantities[name] = Quantity(name, kind, list(refs))
    args = {"quantity": name, "value": float(value)}
    if expr is not None:
        args["expr"] = expr
    c = Constraint("dimension", args, prov, soft=soft)
    c.id = f"h:{len(g.constraints)}"
    return g.add(c)


def _presolve(p: Pattern, g: ConstraintGraph) -> Pattern:
    from .solve import solve
    r = solve(p, g, SolverConfig(max_move_mm=1e9, abort_move_mm=1e9, max_step_mm=10.0, local_first=False,
                                 max_iter=200))
    assert r.max_residual_mm < 1e-3, r.summary()
    return r.pattern


def _copy(case: Tuple[Pattern, ConstraintGraph]) -> Tuple[Pattern, ConstraintGraph]:
    p, g = case
    return p.copy(), ConstraintGraph.from_json(json.loads(json.dumps(g.to_json())))


@lru_cache(maxsize=None)
def _bodice(dims: bool) -> Tuple[Pattern, ConstraintGraph]:
    raw = bodice_with_sleeves()
    g = _graph_from_stitches(raw)
    if dims:
        _add_dim(g, "front_hem", "edge_length", [("front", 0)], 250.0, "0.25*waist + 25")
        _add_dim(g, "back_hem", "edge_length", [("back", 0)], 250.0, "0.25*waist + 25")
        _add_dim(g, "sleeve_hem", "edge_length", [("sleeve", 0)], 220.0, "wrist + 40")
    return _presolve(raw, g), g


def bodice_case(dims: bool = True) -> Tuple[Pattern, ConstraintGraph]:
    """Front/back bodice + sleeve, five plain seams (h:0..h:4), optionally hard body-expression hem dimensions."""
    return _copy(_bodice(dims))


@lru_cache(maxsize=None)
def _bodice_ease() -> Tuple[Pattern, ConstraintGraph]:
    raw = bodice_with_sleeves(ease=0.02, ease_type="ease")
    long_b = {2: "b", 3: "b"}            # the sleeve cap (side b of the stitch) is the long side
    g0 = _graph_from_stitches(raw, ease_r_max=0.015, ease_long=long_b)
    p = _presolve(raw, g0)               # cap / armhole ratio ends on 1.015 ...
    g = _graph_from_stitches(raw, ease_r_max=0.03, ease_long=long_b)   # ... strictly inside [1, 1.03]
    return p, g


def bodice_ease_case() -> Tuple[Pattern, ConstraintGraph]:
    """Bodice whose sleeve cap is eased into the armholes (ease r_max = 3 %, current ratio 1.5 %)."""
    return _copy(_bodice_ease())


@lru_cache(maxsize=None)
def _skirt() -> Tuple[Pattern, ConstraintGraph]:
    p = gathered_skirt()
    g = _graph_from_stitches(p)
    _add_dim(g, "band_waist", "edge_length", [("band_f", 0)], 350.0, "0.5*waist - 100")
    return p, g


def skirt_case() -> Tuple[Pattern, ConstraintGraph]:
    """Half skirt gathered (r = 1.5) onto a waistband whose length follows the waist measurement."""
    return _copy(_skirt())


MIRROR_AXIS = {"point": [0.0, 0.0], "dir": [0.0, 1.0]}


@lru_cache(maxsize=None)
def _mirror() -> Tuple[Pattern, ConstraintGraph]:
    p, g = bodice_case(dims=False)
    p.panels["front_r"] = make_mirrored_panel(p.panels["front"], MIRROR_AXIS, "front_r")
    c = Constraint("mirror", {"panel_a": "front", "panel_b": "front_r", "axis": dict(MIRROR_AXIS)}, "harvested")
    c.id = f"h:{len(g.constraints)}"
    g.add(c)
    # hem of front_r: reversed loop, old edge 0 -> new edge n-1
    n = p.panels["front_r"].n_edges()
    g.quantities["front_r_hem"] = Quantity("front_r_hem", "edge_length", [("front_r", n - 1)])
    return p, g


def mirror_case() -> Tuple[Pattern, ConstraintGraph]:
    """Bodice plus `front_r`, the mirror image of `front` (x -> -x in front's frame); quantity front_r_hem."""
    return _copy(_mirror())


def dart_case(perturb: float = 4.0) -> Tuple[Pattern, ConstraintGraph]:
    """Skirt back panel with a waist dart; leg1 is lengthened by moving its waist end."""
    V = [(0, 0), (300, 0), (300, 400), (165, 400), (150, 300), (135, 400), (0, 400)]
    n = len(V)
    edges = [Line(V[i], V[(i + 1) % n]) for i in range(n)]
    pan = Panel("skirt_b", np.asarray(V, float), [(i, (i + 1) % n) for i in range(n)], edges,
                roles=["hem", "seam", "seam", "dart_leg", "dart_leg", "seam", "fold"])
    pan.vertices[3] += np.array([perturb * 0.6, perturb * 0.8])
    pan.sync_edges()
    p = Pattern("dart_skirt", {"skirt_b": pan}, [], meta={"synthetic": True})
    g = ConstraintGraph(meta={"source": "synthetic"})
    c = Constraint("dart", {"leg1": ("skirt_b", 3), "leg2": ("skirt_b", 4), "apex": ("skirt_b", 4)}, "harvested")
    c.id = "h:0"
    g.add(c)
    return p, g


def tangent_case(kink_deg: float = 4.0) -> Tuple[Pattern, ConstraintGraph]:
    """Panel whose two curved top edges meet at vertex 3 with a kink of `kink_deg` degrees."""
    V = np.array([(0, 0), (200, 0), (200, 150), (100, 250), (0, 150)], float)
    c2 = np.array([190.0, 235.0])
    t_in = V[3] - c2
    a = math.radians(kink_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    c3 = V[3] + 0.8 * (R @ t_in)
    edges = [Line(V[0], V[1]), Line(V[1], V[2]), QuadBezier(V[2], c2, V[3]), QuadBezier(V[3], c3, V[4]), Line(V[4], V[0])]
    pan = Panel("yoke", V, [(i, (i + 1) % 5) for i in range(5)], edges, roles=["seam", "seam", "opening", "opening", "fold"])
    p = Pattern("tangent_yoke", {"yoke": pan}, [], meta={"synthetic": True})
    g = ConstraintGraph(meta={"source": "synthetic"})
    c = Constraint("tangent", {"panel": "yoke", "vertex": 3}, "harvested")
    c.id = "h:0"
    g.add(c)
    return p, g


def all_cases() -> List[Tuple[str, Pattern, ConstraintGraph]]:
    return [("bodice", *bodice_case()), ("bodice_ease", *bodice_ease_case()), ("skirt", *skirt_case()),
            ("mirror", *mirror_case()), ("dart", *dart_case(0.0)), ("tangent", *tangent_case(0.0))]
