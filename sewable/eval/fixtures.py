"""Synthetic fixtures for the evaluation harness (tests and dry runs, never reported as results).

* Encoders that write a ``Pattern`` in each baseline's ASSUMED output format (the inverse of the loaders in
  :mod:`sewable.eval.baselines`, using the same ``*_ASSUMPTIONS``), so every loader can be round-trip tested.
* ``synthetic_garments``: clean, sewable-by-construction garments from ``sewable.core.synth`` with varied sizes.
* ``perturb_pattern``: vertex noise that imitates a free-form generator treating both sides of a seam independently.
* ``synthetic_sim_diagnostics``: per-frame simulation diagnostics in the format consumed by
  :func:`sewable.eval.stats.threshold_sweep`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from sewable.core import ConstraintGraph, Pattern, seam_relations_from_stitches
from sewable.core.synth import bodice_with_sleeves, gathered_skirt

from .baselines import (AIPPAREL_ASSUMPTIONS, PATTERNGSL_ASSUMPTIONS, SEWFORMER_ASSUMPTIONS, SEWINGLDM_ASSUMPTIONS,
                        abs_to_rel)

__all__ = ["to_gcd_spec", "to_aipparel_tokens", "to_neuraltailor", "to_sewingldm", "to_patterngsl", "write_fixture",
           "synthetic_garments", "perturb_pattern", "synthetic_sim_diagnostics", "clean_bodice"]

CM = 10.0  # mm per cm


# ----------------------------------------------------------------------------------------------------------
def _loop_order(panel) -> List[int]:
    """Edge indices in loop order starting at edge 0 (panels from core are already ordered)."""
    return list(range(panel.n_edges()))


def _quat_from_euler(rot_deg: Sequence[float]) -> List[float]:
    from scipy.spatial.transform import Rotation
    return [float(x) for x in Rotation.from_euler("xyz", rot_deg, degrees=True).as_quat()]


def _quad_approx_rel(e) -> List[float]:
    """Relative control of a quadratic through the edge midpoint (used for formats without cubic/arc)."""
    S, E = e.start, e.end
    M = np.asarray(e.point(0.5), float).reshape(2)
    c = 2 * M - 0.5 * (S + E)
    return abs_to_rel(S, E, c)


def _arc_rel(e) -> List[Any]:
    return [float(e.radius) / max(float(np.linalg.norm(e.end - e.start)), 1e-9), bool(e.large_arc), e.center_side == "right"]


def _arc_gc(e) -> List[Any]:
    """pygarment CircleEdge params (verified against GCD v2, see core.pattern._arc_from_gc): absolute radius in cm,
    large_arc, right = the arc bulges to the right of travel (centre opposite the bulge for a minor arc)."""
    bulge_right = (e.center_side == "right") if e.large_arc else (e.center_side == "left")
    return [float(e.radius) / CM, int(bool(e.large_arc)), int(bulge_right)]


# ----------------------------------------------------------------------------------------------------------
def to_gcd_spec(p: Pattern) -> Dict[str, Any]:
    """GarmentCode / GCD ``*_specification.json`` content (cm, relative curvature)."""
    panels = {}
    for name, pan in p.panels.items():
        edges = []
        for e, (i, j) in zip(pan.edges, pan.endpoints):
            ej: Dict[str, Any] = {"endpoints": [int(i), int(j)]}
            if e.kind == "quadratic":
                ej["curvature"] = {"type": "quadratic", "params": [abs_to_rel(e.start, e.end, e.pts[1])]}
            elif e.kind == "cubic":
                ej["curvature"] = {"type": "cubic", "params": [abs_to_rel(e.start, e.end, e.pts[1]), abs_to_rel(e.start, e.end, e.pts[2])]}
            elif e.kind == "arc":
                ej["curvature"] = {"type": "circle", "params": _arc_gc(e)}
            edges.append(ej)
        pj: Dict[str, Any] = {"vertices": (pan.vertices / CM).tolist(), "edges": edges}
        if pan.placement:
            pj["translation"] = [x / CM for x in pan.placement.get("translation", [0, 0, 0])]
            pj["rotation"] = list(pan.placement.get("rotation", [0, 0, 0]))
        panels[name] = pj
    st = [[{"panel": s.a[0], "edge": int(s.a[1])}, {"panel": s.b[0], "edge": int(s.b[1])}] for s in p.stitches]
    return {"pattern": {"panels": panels, "stitches": st, "panel_order": list(p.panels)},
            "properties": {"units_in_meter": 100, "curvature_coords": "relative"}, "parameters": {}}


def to_aipparel_tokens(p: Pattern) -> Dict[str, Any]:
    """AIpparel drawing-command token JSON (layout B of :func:`load_aipparel`)."""
    A = AIPPAREL_ASSUMPTIONS
    inv = {"line": "<L>", "quadratic": "<Q>", "cubic": "<B>", "arc": "<A>"}
    tags: Dict[Tuple[str, int], str] = {}
    for k, s in enumerate(p.stitches):
        tags[tuple(s.a)] = tags[tuple(s.b)] = f"<t{k}>"
    panels = []
    for name, pan in p.panels.items():
        V0 = pan.vertices[pan.endpoints[0][0]]
        edges = []
        n = pan.n_edges()
        for k in _loop_order(pan):
            e = pan.edges[k]
            closing = k == n - 1
            cmd = inv[e.kind]
            if closing:
                cmd = "<c" + cmd[1:]
            ej: Dict[str, Any] = {"cmd": cmd}
            if not closing:
                ej["end"] = ((e.end - V0) / A["units_to_mm"]).tolist()
            if e.kind == "quadratic":
                ej["params"] = [abs_to_rel(e.start, e.end, e.pts[1])]
            elif e.kind == "cubic":
                ej["params"] = [abs_to_rel(e.start, e.end, e.pts[1]), abs_to_rel(e.start, e.end, e.pts[2])]
            elif e.kind == "arc":
                ej["params"] = _arc_rel(e)
            ej["tag"] = tags.get((name, k))
            edges.append(ej)
        pj: Dict[str, Any] = {"name": name, "edges": edges}
        if pan.placement:
            pj["translation"] = [x / A["units_to_mm"] for x in pan.placement.get("translation", [0, 0, 0])]
            pj["rotation"] = list(pan.placement.get("rotation", [0, 0, 0]))
        panels.append(pj)
    return {"format": A["format_tag"], "name": p.name, "panels": panels}


def _tag_vectors(p: Pattern, seed: int = 0) -> Dict[Tuple[str, int], np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {}
    for k, s in enumerate(p.stitches):
        t = rng.normal(size=3)
        t = 5.0 * (k + 1) * t / np.linalg.norm(t)   # well separated tags
        out[tuple(s.a)] = t
        out[tuple(s.b)] = t + 0.01
    return out


def to_neuraltailor(p: Pattern, max_panels: Optional[int] = None, max_edges: Optional[int] = None) -> Dict[str, np.ndarray]:
    """NeuralTailor / SewFormer tensors (layout B of :func:`load_sewformer`), zero-padded."""
    A = SEWFORMER_ASSUMPTIONS
    sc = A["units_to_mm"]
    names = list(p.panels)
    Np = max_panels or len(names)
    Ne = max_edges or max(pan.n_edges() for pan in p.panels.values())
    O = np.zeros((Np, Ne, 4))
    R = np.zeros((Np, 4))
    T = np.zeros((Np, 3))
    tags = np.zeros((Np, Ne, 3))
    free = np.ones((Np, Ne), dtype=bool)
    tv = _tag_vectors(p)
    for pi, name in enumerate(names):
        pan = p.panels[name]
        for k, e in enumerate(pan.edges):
            O[pi, k, :2] = (e.end - e.start) / sc
            if e.kind != "line":
                O[pi, k, 2:] = abs_to_rel(e.start, e.end, e.pts[1]) if e.kind == "quadratic" else _quad_approx_rel(e)
            if (name, k) in tv:
                tags[pi, k] = tv[(name, k)]
                free[pi, k] = False
        if pan.placement:
            T[pi] = np.asarray(pan.placement.get("translation", [0, 0, 0])) / sc
            R[pi] = _quat_from_euler(pan.placement.get("rotation", [0, 0, 0]))
    K = A["keys"]
    return {K["outlines"]: O, K["rotations"]: R, K["translations"]: T, K["stitch_tags"]: tags,
            K["free_edges_mask"]: free, K["panel_names"]: np.array(names + [f"pad_{i}" for i in range(Np - len(names))])}


def to_sewingldm(p: Pattern, max_edges: Optional[int] = None) -> Dict[str, np.ndarray]:
    """SewingLDM 29-D edge vectors (N_p, N_i, 29)."""
    A = SEWINGLDM_ASSUMPTIONS
    L = A["layout"]
    sc = A["units_to_mm"]
    code = {v: k for k, v in A["type_code"].items()}
    names = list(p.panels)
    Ne = max_edges or max(pan.n_edges() for pan in p.panels.values())
    X = np.zeros((len(names), Ne, A["dim"]))
    tv = _tag_vectors(p)

    def put(row, key, val):
        a, b = L[key]
        row[a:b] = val

    for pi, name in enumerate(names):
        pan = p.panels[name]
        quat = _quat_from_euler(pan.placement.get("rotation", [0, 0, 0])) if pan.placement else [0, 0, 0, 1]
        tr = np.asarray(pan.placement.get("translation", [0, 0, 0])) / sc if pan.placement else np.zeros(3)
        for k, e in enumerate(pan.edges):
            row = X[pi, k]
            put(row, "edge_vec", (e.end - e.start) / sc)
            c = code[e.kind]
            put(row, "type_flags", [c // 2, c % 2])
            if e.kind == "quadratic":
                put(row, "quad_ctrl", abs_to_rel(e.start, e.end, e.pts[1]))
            elif e.kind == "cubic":
                put(row, "cubic_ctrl", abs_to_rel(e.start, e.end, e.pts[1]) + abs_to_rel(e.start, e.end, e.pts[2]))
            elif e.kind == "arc":
                _, R_, theta = e._geom()
                put(row, "circle", [e.radius / sc, theta, float(e.large_arc), float(e.center_side == "right")])
            if (name, k) in tv:
                put(row, "stitch_tag", tv[(name, k)])
                put(row, "stitch_mask", [1.0])
            put(row, "rotation", quat)
            put(row, "translation", tr)
    return {"edges": X, "panel_names": np.array(names)}


def to_patterngsl(p: Pattern, sigma: float = 2.0, n_samples: int = 8, arcs_as_samples: bool = True) -> Dict[str, Any]:
    """PatternGSL JSON; arcs (and, if requested, all curves) written as ``curve`` with N_s relative samples."""
    names = list(p.panels)
    idx = {n: i for i, n in enumerate(names)}
    panels = []
    for name in names:
        pan = p.panels[name]
        edges = []
        for e, (i, j) in zip(pan.edges, pan.endpoints):
            ej: Dict[str, Any] = {"type": e.kind, "endpoints": [int(i), int(j)]}
            if e.kind == "quadratic":
                ej["params"] = [abs_to_rel(e.start, e.end, e.pts[1])]
            elif e.kind == "cubic":
                ej["params"] = [abs_to_rel(e.start, e.end, e.pts[1]), abs_to_rel(e.start, e.end, e.pts[2])]
            elif e.kind == "arc":
                if arcs_as_samples:
                    ts = np.linspace(0, 1, n_samples + 2)[1:-1]
                    ej = {"type": "curve", "endpoints": [int(i), int(j)],
                          "samples": [abs_to_rel(e.start, e.end, np.asarray(e.point(float(t))).reshape(2)) for t in ts]}
                else:
                    ej["params"] = _arc_rel(e)
            edges.append(ej)
        pj: Dict[str, Any] = {"id": name, "vertices": (pan.vertices / CM * sigma).tolist(), "edges": edges}
        if pan.placement:
            pj["translation"] = [x / CM for x in pan.placement.get("translation", [0, 0, 0])]
            pj["rotation"] = list(pan.placement.get("rotation", [0, 0, 0]))
        panels.append(pj)
    st = [[[idx[s.a[0]], int(s.a[1])], [idx[s.b[0]], int(s.b[1])]] for s in p.stitches]
    return {"meta": {"scale": sigma, "num_panels": len(names), "num_samples": n_samples, "units_in_meter": 100},
            "panels": panels, "stitches": st, "name": p.name}


def write_fixture(fmt: str, p: Pattern, out_dir: Union[str, Path]) -> Path:
    """Write ``p`` in format ``fmt`` (aipparel | aipparel_spec | sewformer | sewformer_spec | sewingldm | chatgarment |
    garmentx | garmentgpt | patterngsl) under ``out_dir`` and return the path the loader should be given."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if fmt in ("chatgarment", "garmentx", "garmentgpt", "aipparel_spec", "sewformer_spec", "gcd"):
        sub = out / p.name
        sub.mkdir(parents=True, exist_ok=True)
        f = sub / f"{p.name}_specification.json"
        f.write_text(json.dumps(to_gcd_spec(p)))
        return sub if fmt in ("chatgarment", "garmentx") else f
    if fmt == "aipparel":
        f = out / f"{p.name}.aipparel.json"
        f.write_text(json.dumps(to_aipparel_tokens(p)))
        return f
    if fmt == "sewformer":
        f = out / f"{p.name}.sewformer.npz"
        np.savez(f, **to_neuraltailor(p, max_panels=len(p.panels) + 1, max_edges=max(x.n_edges() for x in p.panels.values()) + 2))
        return f
    if fmt == "sewingldm":
        f = out / f"{p.name}.sewingldm.npz"
        np.savez(f, **to_sewingldm(p, max_edges=max(x.n_edges() for x in p.panels.values()) + 2))
        return f
    if fmt == "patterngsl":
        f = out / f"{p.name}.gsl.json"
        f.write_text(json.dumps(to_patterngsl(p)))
        return f
    raise KeyError(fmt)


# ----------------------------------------------------------------------------------------------------------
def clean_bodice(body_w: float = 150.0, sleeve_len: float = 300.0, ease: float = 0.0, ease_type: str = "plain") -> Pattern:
    """Bodice + sleeve whose sleeve cap matches the armhole. ``body_w`` is clipped to [150, 170] mm: outside that
    range the default synth geometry leaves a sleeve-cap mismatch (51 mm at the default body_w = 250; the cap chord
    exceeds the armhole length, see docs/CORE_CHANGE_REQUESTS.md)."""
    bw = float(np.clip(body_w, 150.0, 170.0))
    return bodice_with_sleeves(ease=ease, body_w=bw, shoulder_x=bw - 50.0, neck_x=40.0 + (bw - 150.0) / 2.0,
                               sleeve_len=sleeve_len, ease_type=ease_type)


def synthetic_garments(n: int = 10, seed: int = 0) -> List[Tuple[Pattern, ConstraintGraph]]:
    """Clean synthetic ground-truth garments with their (stitch-derived, provenance 'harvested' stand-in) graphs."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        if i % 3 == 2:
            ratio = float(rng.choice([1.3, 1.5, 2.0]))
            p = gathered_skirt(waist=float(rng.uniform(300, 380)), gather_ratio=ratio, length=float(rng.uniform(450, 700)))
            for s in p.stitches:
                if s.type == "gather":
                    s.meta["ratio"] = ratio   # the program parameter (declared intent), never a measured ratio
        else:
            p = clean_bodice(body_w=float(rng.uniform(150, 170)), sleeve_len=float(rng.uniform(250, 350)))
        p.name = f"syn{i:04d}"
        g = seam_relations_from_stitches(p, provenance="harvested")
        g.meta["synthetic"] = True
        out.append((p, g))
    return out


def perturb_pattern(p: Pattern, sigma_mm: float = 3.0, seed: int = 0, keep_ctrl_relative: bool = True) -> Pattern:
    """Independent Gaussian noise on every vertex (and control point), like a free-form generator."""
    rng = np.random.default_rng(seed)
    q = p.copy()
    for pan in q.panels.values():
        old = pan.vertices.copy()
        pan.vertices = pan.vertices + rng.normal(scale=sigma_mm, size=pan.vertices.shape)
        for e, (i, j) in zip(pan.edges, pan.endpoints):
            if len(e.pts) > 2:
                shift = 0.5 * ((pan.vertices[i] - old[i]) + (pan.vertices[j] - old[j]))
                for k in range(1, len(e.pts) - 1):
                    e.pts[k] = e.pts[k] + shift + rng.normal(scale=sigma_mm, size=2)
        pan.sync_edges()
    q.meta["perturbed_sigma_mm"] = sigma_mm
    return q


def synthetic_sim_diagnostics(n: int = 100, n_frames: int = 400, seed: int = 0, sim: str = "simA",
                              motion_grid_mm: Sequence[float] = (0.1, 0.3, 1.0, 3.0), fail_rate: float = 0.2,
                              crash_rate: float = 0.03) -> List[Dict[str, Any]]:
    """Per-frame diagnostics with an exponentially settling motion profile (format of stats.threshold_sweep)."""
    rng = np.random.default_rng(seed)
    grid = np.asarray(motion_grid_mm, float)
    out = []
    t = np.arange(n_frames)
    for i in range(n):
        settle = rng.uniform(50, 300)
        floor = rng.uniform(0.0, 0.03) if rng.random() < fail_rate else rng.uniform(0.0, 0.008)
        base = 0.6 * np.exp(-t / settle)[:, None] * np.exp(-grid / 1.5)[None, :] + floor * np.exp(-grid / 0.5)[None, :]
        moving = np.clip(base + rng.normal(scale=0.0005, size=base.shape), 0, 1)
        moving = np.minimum.accumulate(moving, axis=1)  # fraction above m is non-increasing in m
        body = np.maximum(0, (rng.poisson(3, n_frames) * np.exp(-t / settle)).astype(int))
        selfc = np.maximum(0, (rng.poisson(1, n_frames) * (rng.random() < 0.3)).astype(int))
        out.append({"id": f"p{i:04d}", "sim": sim, "seed": seed, "crashed": bool(rng.random() < crash_rate),
                    "motion_grid_mm": grid.tolist(), "moving_frac": moving.tolist(),
                    "body_collisions": body.tolist(), "self_collisions": selfc.tolist(), "n_frames": n_frames})
    return out
