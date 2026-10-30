"""check_pattern: run every applicable SewCheck layer; layers without their inputs are marked `skip`."""
from __future__ import annotations

from typing import Any, Dict, Optional

from ..core.constraints import ConstraintGraph
from ..core.pattern import Pattern
from .config import CheckConfig
from .report import Report
from .t0_structure import check_t0
from .t1_cut import check_t1
from .t2_seams import check_t2
from .t2g_grain import check_t2g
from .t3_export import check_t3
from .t4_marker import check_t4
from .t5_sim import check_t5

CHECK_VERSION = "1.0.0"


def check_pattern(pattern: Pattern, graph: Optional[ConstraintGraph] = None, cfg: Optional[CheckConfig] = None,
                  compiled=None, dxf_path: Optional[str] = None, sim_results: Optional[Dict[str, Any]] = None,
                  cad_results: Optional[Dict[str, Any]] = None) -> Report:
    """T0 structure, T1 cut geometry, T2 seams by declared intent, T2g grain/fold, T3 export (needs `compiled`
    or `dxf_path`), T4 marker (needs `compiled`), T5 simulation (needs `sim_results`)."""
    cfg = cfg or CheckConfig()
    cfg.validate()
    rep = Report(pattern.name, meta={"check_version": CHECK_VERSION, "graph": graph is not None,
                                     "n_panels": len(pattern.panels), "n_stitches": len(pattern.stitches)})
    if compiled is not None:
        rep.meta["compile_version"] = compiled.version
    if check_t0(pattern, rep, cfg, graph):
        check_t1(pattern, rep, cfg)
        check_t2(pattern, rep, cfg, graph)
        check_t2g(pattern, rep, cfg, graph, compiled)
    else:
        for lv in ("T1", "T2", "T2g"):
            rep.add(lv, "blocked", "skip", message="T0 structure failed")
    check_t3(pattern, rep, cfg, compiled, dxf_path, cad_results)
    check_t4(rep, cfg, compiled)
    check_t5(rep, cfg, sim_results)
    return rep
