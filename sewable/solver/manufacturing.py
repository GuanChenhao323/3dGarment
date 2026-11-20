"""Explicit manufacturing gate, separate from legacy D-006 solver acceptance."""
from __future__ import annotations
from .accept import accepted

def validate_manufacturable(result, graph=None, check_config=None):
    from ..check import check_pattern
    from .solve import _evaluate
    from ..core.constraints import RESIDUAL_TOL_MM
    graph = result.graph if result.graph is not None else graph
    if graph is None:raise ValueError('manufacturing validation requires the actual constraint graph')
    report=check_pattern(result.pattern,graph,check_config)
    _,hard,soft=_evaluate(result.pattern,graph)
    levels={lv:report.evaluated(lv) and report.passed(lv) for lv in ('T0','T1','T2')}
    ok=accepted(result) and all(levels.values()) and hard<RESIDUAL_TOL_MM
    return dict(solver_accepted=accepted(result),manufacturable=bool(ok),SPR=report.spr(),
                levels=levels,hard_max_mm=hard,soft_max_mm=soft,hard_ok=hard<RESIDUAL_TOL_MM,
                hard_soft_ok=hard<RESIDUAL_TOL_MM and soft<RESIDUAL_TOL_MM,
                failures=[i.to_dict() for i in report.items if i.level in levels and i.status=='fail'],
                report=report.to_json())
