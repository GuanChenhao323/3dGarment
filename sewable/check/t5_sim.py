"""T5 simulation: ingests an EXTERNAL simulation results dict (pipeline D3/D5, or another simulator).

Expected keys (all optional):
  static_reached: bool          static criterion met (1.5 % / 0.3 mm / 2400 frames, pipeline XPBDConfig)
  frames: int
  penetrations: int             body-penetrating cloth vertices at the static frame
  n_vertices: int               for the penetration ratio
  seam_alignment_mm: {stitch: mm} or [mm, ...]   residual gap of each sewn seam at the static frame
  simulator: str
Thresholds in CheckConfig (sim_*) are uncalibrated until E4 (SSR reliability study).
"""
from __future__ import annotations

from typing import Any, Dict, Optional

from .config import CheckConfig
from .report import Report

L = "T5"


def check_t5(rep: Report, cfg: CheckConfig, sim_results: Optional[Dict[str, Any]] = None) -> None:
    if not sim_results:
        rep.add(L, "simulation", "skip", message="external: pass sim_results from the XPBD pipeline")
        return
    base = {"simulator": sim_results.get("simulator", "unknown")}
    if "static_reached" in sim_results:
        ok = bool(sim_results["static_reached"])
        st = "pass" if ok else ("fail" if cfg.sim_require_static else "warn")
        rep.add(L, "static_reached", st, {**base, "frames": sim_results.get("frames")}, float(ok), 1.0, "",
                "" if ok else "simulation did not reach the static criterion")
    if "penetrations" in sim_results:
        n = int(sim_results["penetrations"])
        nv = sim_results.get("n_vertices")
        ratio = n / nv if nv else None
        if n <= cfg.sim_max_penetrations:
            st = "pass"
        elif n > cfg.sim_fail_penetrations or (ratio is not None and cfg.sim_max_penetration_ratio is not None
                                               and ratio > cfg.sim_max_penetration_ratio):
            st = "fail"
        else:
            st = "warn"
        rep.add(L, "penetrations", st, {**base, "ratio": ratio}, n, cfg.sim_max_penetrations, "vertices",
                "" if st == "pass" else "cloth penetrates the body")
    sa = sim_results.get("seam_alignment_mm")
    if sa is not None:
        items = sa.items() if isinstance(sa, dict) else enumerate(sa)
        for k, v in items:
            v = float(v)
            st = "pass" if v <= cfg.sim_seam_pass_mm else ("warn" if v <= cfg.sim_seam_fail_mm else "fail")
            rep.add(L, "seam_alignment", st, {**base, "stitch": k}, v,
                    cfg.sim_seam_pass_mm if st == "pass" else cfg.sim_seam_fail_mm, "mm",
                    "" if st == "pass" else "sewn seam did not close in simulation")
