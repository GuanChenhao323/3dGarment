"""T2g grain and fold annotations, judged against the DECLARATION (never against the panel's own axes).

grain_present         every piece carries a `grain` constraint (strict policy: fail, lenient: warn, off: skip)
grain_dir             declared direction is a finite non-zero vector (normalised by the compiler)
grain_mirror          for mirror(a, b): grain(b) equals the reflection of grain(a), mapped into b's frame
grain_compiled        compiled grain line (if a CompiledPattern is given) parallel to the declaration
fold_edge             fold constraint references a straight, unstitched edge
fold_undeclared       edge role 'fold' without a fold constraint (export would cut it as a half piece)
grain_fold_alignment  grain declared parallel to a declared fold line (on-fold pieces are cut on grain)
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np

from ..core.constraints import ConstraintGraph
from ..core.geometry import unit
from ..core.pattern import Pattern
from .config import CheckConfig
from .report import Report

L = "T2g"


def _angle_deg(u, v, undirected: bool = True) -> float:
    u, v = unit(np.asarray(u, float)), unit(np.asarray(v, float))
    c = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if undirected:
        c = abs(c)
    return math.degrees(math.acos(c))


def check_t2g(p: Pattern, rep: Report, cfg: CheckConfig, graph: Optional[ConstraintGraph] = None, compiled=None) -> None:
    if cfg.grain_policy == "off":
        rep.add(L, "grain_present", "skip", message="grain policy off")
        return
    grains: Dict[str, np.ndarray] = {}
    if graph is not None:
        for c in graph.by_type("grain"):
            pn = c.args["panel"]
            d = np.asarray(c.args["dir"], float)
            if d.shape != (2,) or not np.all(np.isfinite(d)) or np.linalg.norm(d) < 1e-9:
                rep.add(L, "grain_dir", "fail", {"panel": pn, "constraint": c.id}, message="grain direction is not a valid vector")
                continue
            if pn in grains and _angle_deg(grains[pn], d) > cfg.grain_angle_tol_deg:
                rep.add(L, "grain_dir", "fail", {"panel": pn, "constraint": c.id}, message="conflicting grain constraints")
            grains[pn] = d
    missing_status = "fail" if cfg.grain_policy == "strict" else "warn"
    for name in p.panels:
        if name in grains:
            rep.add(L, "grain_present", "pass", {"panel": name})
        else:
            rep.add(L, "grain_present", missing_status, {"panel": name, "policy": cfg.grain_policy},
                    message="no grain declared; the compiler would default it (provenance 'configured')")
    if graph is not None:
        from ..compile.geom import mirror_residual, reflect_dir
        for c in graph.by_type("mirror"):
            pa, pb = c.args["panel_a"], c.args["panel_b"]
            if pa not in p.panels or pb not in p.panels:
                continue
            ids = {"constraint": c.id, "panels": [pa, pb]}
            if (pa in grains) != (pb in grains):
                rep.add(L, "grain_mirror", "warn", ids, message="grain declared on only one side of a mirror pair")
                continue
            if pa not in grains:
                continue
            r = mirror_residual(p.panels[pa], p.panels[pb], c.args["axis"])
            expected = r["R"] @ reflect_dir(grains[pa], c.args["axis"]["dir"])
            ang = _angle_deg(expected, grains[pb])
            rep.add(L, "grain_mirror", "pass" if ang <= cfg.grain_angle_tol_deg else "fail", ids, ang,
                    cfg.grain_angle_tol_deg, "deg", "" if ang <= cfg.grain_angle_tol_deg else
                    "grain not preserved under the declared mirror")
        stitched = p.stitched_edges()
        fold_refs = set()
        for c in graph.by_type("fold"):
            pn, ei = c.args["panel"], int(c.args["edge"])
            fold_refs.add((pn, ei))
            ids = {"constraint": c.id, "panel": pn, "edge": ei}
            if pn not in p.panels or not (0 <= ei < p.panels[pn].n_edges()):
                rep.add(L, "fold_edge", "fail", ids, message="fold references a missing edge")
                continue
            e = p.panels[pn].edges[ei]
            dev = _straightness(e)
            if (pn, ei) in stitched:
                rep.add(L, "fold_edge", "fail", ids, message="fold edge is also stitched")
            elif dev > cfg.fold_straight_tol_mm:
                rep.add(L, "fold_edge", "fail", ids, dev, cfg.fold_straight_tol_mm, "mm", "fold edge is not straight")
            else:
                rep.add(L, "fold_edge", "pass", ids, dev, cfg.fold_straight_tol_mm, "mm")
            if pn in grains:
                ang = _angle_deg(grains[pn], e.end - e.start)
                st = "pass" if ang <= cfg.grain_angle_tol_deg else "warn"
                rep.add(L, "grain_fold_alignment", st, ids, ang, cfg.grain_angle_tol_deg, "deg",
                        "" if st == "pass" else "declared grain is not parallel to the declared fold")
        for name, pan in p.panels.items():
            for i, role in enumerate(pan.roles):
                if role == "fold" and (name, i) not in fold_refs:
                    rep.add(L, "fold_undeclared", "warn", {"panel": name, "edge": i},
                            message="edge role 'fold' without a fold constraint")
    if compiled is not None:
        for name, pc in compiled.pieces.items():
            g = pc.grain.value
            d = g[1] - g[0]
            ids = {"panel": name, "provenance": pc.grain.provenance}
            if name in grains:
                ang = _angle_deg(grains[name], d)
                rep.add(L, "grain_compiled", "pass" if ang <= cfg.grain_angle_tol_deg else "fail", ids, ang,
                        cfg.grain_angle_tol_deg, "deg", "" if ang <= cfg.grain_angle_tol_deg else
                        "compiled grain line differs from the declaration")


def _straightness(e) -> float:
    t = np.linspace(0, 1, 33)
    P = np.vstack([np.asarray(e.point(tt), float).reshape(2) for tt in t])
    a, b = e.start, e.end
    d = unit(b - a)
    rel = P - a
    return float(np.max(np.abs(rel[:, 0] * d[1] - rel[:, 1] * d[0])))
