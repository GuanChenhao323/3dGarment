"""Replay complete edit graphs with alternative numerical paths and audit failed constraints."""

from condition_gather_edit import dimension
from sewable.check import check_pattern
from sewable.solver import SolverConfig, accepted, solve
from sewable.solver.constraints import is_hard
from sewable.solver.edit import prepare_edit


def diagnose(
    pattern,
    graph,
    oracle,
    raw,
    case,
    factor,
    frozen,
    *,
    frozen_only=False,
    budget_retry=False,
):
    long, short = tuple(case["long"]), tuple(case["short"])
    trials = []
    for previous in frozen:
        delta = previous["delta"]
        target = raw.edge(short).length() + delta
        request = dimension("observed_short_dimension", short, target)
        p, g, cfg, _ = prepare_edit(
            pattern, graph, request, SolverConfig(max_move_mm=5.0, move_budget="fail")
        )
        by_id = {c.id: c for c in g.constraints}
        for method, settings in (
            ("frozen", {}),
            ("global", {"local_first": False}),
            ("explicit_mirror", {"eliminate_mirror": False}),
            ("global_explicit", {"local_first": False, "eliminate_mirror": False}),
        ):
            if frozen_only and method != "frozen":
                continue
            result = solve(p, g, cfg.replace(**settings))
            ok = bool(accepted(result))
            out = result.pattern if ok else p
            report = check_pattern(out, oracle).to_json()
            valid = all(
                report["summary"][tier]["status"] in ("pass", "warn")
                for tier in ("T0", "T1", "T2")
            )
            x, y = out.edge(long).length(), out.edge(short).length()
            meets = abs(y - target) <= 0.1 and abs(x / factor - y) <= 3
            if method == "frozen" and (
                ok != previous["accepted"]
                or valid != previous["program_pass"]
                or meets != previous["meets"]
                or result.reason != previous["reason"]
                or abs(y - previous["short_mm"]) > 1e-6
                or abs(x - previous["long_mm"]) > 1e-6
            ):
                raise ValueError("Frozen edit mismatch")
            retry = None
            if budget_retry and result.reason == "moved_too_much":
                from probe_budget_feasibility import probe_pattern

                evidence, alternative = probe_pattern(p, g, oracle, cfg, result)
                retry = {
                    "selected": evidence["selected"],
                    "accepted": alternative is not None,
                }
                if alternative is not None:
                    chosen = evidence[evidence["selected"]]
                    u, v = (
                        alternative.edge(long).length(),
                        alternative.edge(short).length(),
                    )
                    retry.update(
                        max_move_mm=chosen["max_move_mm"],
                        residual_mm=chosen["residual_mm"],
                        program_pass=chosen["joint"],
                        long_mm=u,
                        short_mm=v,
                        meets=abs(v - target) <= 0.1 and abs(u / factor - v) <= 3,
                    )
            failing = []
            for cid, residual in result.residuals.items():
                c = by_id[cid]
                if is_hard(c) and abs(residual) >= cfg.tol_mm:
                    failing.append(
                        {"id": cid, "type": c.type, "args": c.args, "mm": residual}
                    )
            trials.append(
                {
                    "delta": delta,
                    "path": method,
                    "accepted": ok,
                    "program_pass": valid,
                    "meets": meets,
                    "reason": result.reason,
                    "hard_max_mm": result.max_residual_mm,
                    "max_move_mm": max(result.moved_mm.values(), default=0),
                    "budget_mm": cfg.max_move_mm,
                    "iterations": result.iterations,
                    "failed_constraints": failing,
                    "budget_retry": retry,
                    "diagnosis": result.diagnostics,
                    "long_mm": x,
                    "short_mm": y,
                    "failed_checks": [
                        i
                        for i in report["items"]
                        if i["status"] == "fail" and i["level"] in ("T0", "T1", "T2")
                    ],
                }
            )
    return trials
