"""D5 report: one JSON per drape with runtime, convergence, penetration, seam alignment, strain, config and
software versions, plus the embedded SewCheck report (when given) and a T5 hook for `sewable.check`."""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

REPORT_FORMAT = "sewable-pipeline-report"
REPORT_VERSION = 1


def _versions() -> Dict[str, Optional[str]]:
    from . import PIPELINE_VERSION
    from .xpbd import XPBD_VERSION
    out: Dict[str, Optional[str]] = {"python": sys.version.split()[0], "platform": platform.platform(),
                                     "pipeline": PIPELINE_VERSION, "xpbd": XPBD_VERSION}
    for mod in ("sewable", "numpy", "scipy", "matplotlib", "warp", "triangle"):
        try:
            m = __import__(mod)
            out[mod] = str(getattr(m, "__version__", "unknown"))
        except Exception:  # noqa: BLE001
            out[mod] = None
    return out


def t5_results(sim, seam_tol_mm: float = 2.0) -> Dict[str, Any]:
    """Compact simulation verdict for SewCheck T5 (`check_pattern(..., sim=...)` hook)."""
    sa = [v for v in sim.seam_alignment_mm]
    worst = max(sim.seam_alignment_max_mm) if sim.seam_alignment_max_mm else 0.0
    pen = sim.penetration
    return {"converged": sim.static_frame is not None, "static_frame": sim.static_frame,
            "frames_simulated": sim.frames_simulated,
            "seam_alignment_mean_mm": float(np.mean(sa)) if sa else 0.0, "seam_alignment_max_mm": float(worst),
            "seams_closed": bool(all(v <= seam_tol_mm for v in sa)), "seam_tol_mm": seam_tol_mm,
            "body_vertices_inside": pen.get("body_vertices_inside", 0),
            "self_intersecting_edges": pen.get("self_intersecting_edges", 0)}


def _check_json(check_report) -> Optional[Dict[str, Any]]:
    if check_report is None:
        return None
    if hasattr(check_report, "to_json"):
        d = check_report.to_json()
        d = d if isinstance(d, (dict, list)) else json.loads(d)
        out: Dict[str, Any] = {"report": d}
        for attr in ("spr",):
            if hasattr(check_report, attr):
                try:
                    out[attr] = bool(getattr(check_report, attr)())
                except Exception:  # noqa: BLE001
                    pass
        return out
    return {"report": check_report}


def build_report(sim, check_report=None, mesh=None, pattern=None, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    mesh = mesh or sim.mesh
    seams = []
    if mesh is not None:
        for k, (a, b, flip) in enumerate(mesh.stitch_refs):
            seams.append({"stitch": k, "a": list(a), "b": list(b), "flip": flip,
                          "n_pairs": int(len(mesh.seam_pairs[k])),
                          "mean_mm": round(sim.seam_alignment_mm[k], 4), "max_mm": round(sim.seam_alignment_max_mm[k], 4)})
    strain_all = [v for v in sim.strain.values()]
    rep: Dict[str, Any] = {
        "format": REPORT_FORMAT, "version": REPORT_VERSION, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pattern": getattr(pattern, "name", None) if pattern is not None else (mesh.meta.get("pattern") if mesh else None),
        "backend": sim.backend, "runtime_s": round(float(sim.runtime_s), 4),
        "convergence": {"static_frame": sim.static_frame, "converged": sim.static_frame is not None,
                        "frames_simulated": sim.frames_simulated, "stopped_by": sim.meta.get("stopped_by"),
                        "criterion": {"fraction": sim.config.get("static_fraction"),
                                      "move_mm": sim.config.get("static_move_mm"),
                                      "consecutive": sim.config.get("static_consecutive"),
                                      "frame_cap": sim.config.get("frame_cap")}},
        "penetration": dict(sim.penetration),
        "seam_alignment": {"per_stitch": seams,
                           "mean_mm": float(np.mean(sim.seam_alignment_mm)) if sim.seam_alignment_mm else 0.0,
                           "max_mm": float(np.max(sim.seam_alignment_max_mm)) if sim.seam_alignment_max_mm else 0.0},
        "strain": {"per_panel": sim.strain,
                   "max": float(max(v["max"] for v in strain_all)) if strain_all else None,
                   "mean": float(np.mean([v["mean"] for v in strain_all])) if strain_all else None},
        "mesh": mesh.summary() if mesh is not None else None,
        "placement": {k: v for k, v in (mesh.meta.get("placement", {}) if mesh is not None else {}).items() if k != "panels"},
        "constraints": sim.meta.get("n_constraints"),
        "t5": t5_results(sim),
        "config": sim.config,
        "versions": _versions(),
        "sewcheck": _check_json(check_report),
    }
    if pattern is not None:
        rep["parse"] = pattern.meta.get("parse")
    if extra:
        rep["extra"] = extra
    return rep


def write_report(sim, check_report, path: Union[str, Path], mesh=None, pattern=None,
                 extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """D5: build the report dict, write it as JSON to `path` and return it."""
    rep = build_report(sim, check_report, mesh, pattern, extra)
    Path(path).write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    return rep
