"""T4 marker: nesting DIAGNOSTIC (compile.nesting.nest_strip). Reports utilisation only; it never fails a
pattern on efficiency. A piece wider than the fabric is reported as `warn` (it cannot be laid on grain)."""
from __future__ import annotations

from .config import CheckConfig
from .report import Report

L = "T4"


def check_t4(rep: Report, cfg: CheckConfig, compiled=None) -> None:
    if compiled is None:
        rep.add(L, "marker_utilisation", "skip", message="needs a CompiledPattern")
        return
    if not cfg.run_nesting:
        rep.add(L, "marker_utilisation", "skip", message="nesting disabled (CheckConfig.run_nesting)")
        return
    from ..compile.nesting import nest_strip
    res = nest_strip(compiled, cfg.fabric_width_mm, compiled.profile.allowed_rotations(), cfg.nest_gap_mm,
                     res_mm=cfg.nest_res_mm, engine=cfg.nest_engine)
    ids = {"engine": res["engine"], "fabric_width_mm": res["fabric_width_mm"], "length_mm": round(res["length_mm"], 1),
           "rotations": res["allow_rotations"]}
    rep.add(L, "marker_utilisation", "pass", ids, res["utilisation"], None, "ratio", "diagnostic only")
    if res["unplaced"]:
        rep.add(L, "marker_unplaced", "warn", {"pieces": res["unplaced"]}, len(res["unplaced"]), 0, "",
                "pieces do not fit across the fabric width on grain")
    rep.meta["nesting"] = {k: v for k, v in res.items() if k != "placements"}
