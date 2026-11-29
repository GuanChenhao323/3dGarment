"""Search for fixed-budget repairs of cases rejected for excessive point motion."""

import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from compare_visible_repairs import full_prediction, require_topology
from sewable.check import check_pattern
from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig, accepted, solve
from sewable.solver.engine import Problem, assemble
from sewable.solver.solve import _degenerate_edges
from trace_sparse_repairs import by_id


def probe(record, prediction, budget, rule):
    geom = record["geometry_text"]
    proposal = full_prediction(prediction, json.loads(geom)["stitches"], rule)
    p, graph, issues = text_to_pattern(json.dumps(proposal), geometry_text=geom)
    reference, oracle, other = text_to_pattern(
        record["messages"][-1]["content"][0]["text"], geometry_text=geom
    )
    if schema_violations(issues + other):
        raise ValueError(issues + other)
    require_topology(reference, p)
    cfg = SolverConfig(max_move_mm=budget, move_budget="fail")
    original = solve(p, graph, cfg)
    return probe_pattern(p, graph, oracle, cfg, original)


def probe_pattern(p, graph, oracle, cfg, original):
    budget = cfg.max_move_mm
    if original.reason != "moved_too_much":
        raise ValueError(f"Original budget rejection did not reproduce: {original.reason}")
    prob = Problem(p, graph, cfg.replace(eliminate_mirror=False))
    ix = prob.vidx

    def certify(pattern):
        # Polish via the existing public solver and remeasure movement against the actual input.
        assessment = Problem(pattern, graph, cfg.replace(eliminate_mirror=False))
        _, pre_hard, pre_soft = assessment.residual_report()
        pre_move = float(np.linalg.norm(ix.read_full(pattern) - prob.X_orig, axis=1).max())
        result = solve(pattern, graph, cfg)
        max_move = float(np.linalg.norm(ix.read_full(result.pattern) - prob.X_orig, axis=1).max())
        grades = check_pattern(result.pattern, oracle).to_json()["summary"]
        levels = {k: grades[k]["status"] for k in ("T0", "T1", "T2")}
        sane = not _degenerate_edges(result.pattern, cfg.min_edge_mm, p)
        feasible = accepted(result) and sane and max_move <= budget
        return {
            "feasible": bool(feasible),
            "before_polish": {"max_move_mm": pre_move, "max_hard_mm": pre_hard, "max_soft_mm": pre_soft},
            "joint": bool(feasible and all(v in ("pass", "warn") for v in levels.values())),
            "max_move_mm": max_move,
            "residual_mm": result.max_residual_mm,
            "levels": levels,
            "reason": result.reason,
        }, result.pattern

    delta = ix.read_full(original.pattern) - prob.X_orig
    radius = budget - 1e-5
    length = np.linalg.norm(delta, axis=1, keepdims=True)
    start = ix.x_from_full(prob.X_orig + delta * np.minimum(1, radius / np.maximum(length, 1e-15)))
    prob.set_x(start)
    clamp, clipped_pattern = certify(prob.pattern)
    cols = np.arange(ix.n_free)

    def cost(x):
        prob.set_x(x)
        rows = [r for r in prob.rows() if r.active()]
        weights = np.array([1.0 if r.kind != "soft" else 1e-6 * r.weight for r in rows])
        v = np.array([r.value for r in rows])
        J = assemble(prob, rows, cols)
        return 0.5 * np.dot(weights * v, v), (weights * v) @ J

    def balls(x):
        diff = ix.full_from_x(x) - prob.X_orig
        return radius**2 - np.einsum("ij,ij->i", diff, diff)

    def ball_jac(x):
        diff = ix.full_from_x(x) - prob.X_orig
        J = np.zeros((ix.n_slots, ix.n_free))
        for k, slot in enumerate(ix.slot_cols):
            J[k, slot] = -2 * diff[k] @ ix.slot_B[k]
        return J

    sol = minimize(
        cost,
        start,
        jac=True,
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": balls, "jac": ball_jac}],
        options={"maxiter": 100, "ftol": 1e-10},
    )
    prob.set_x(sol.x)
    optimized, optimized_pattern = certify(prob.pattern)
    selected = "clipped" if clamp["feasible"] else "optimized" if optimized["feasible"] else "raw"
    metrics = {
        "original": original.summary(),
        "clipped": clamp,
        "optimized": optimized,
        "selected": selected,
        "optimizer_iterations": int(sol.nit),
        "optimizer_message": str(sol.message),
    }
    return metrics, {"optimized": optimized_pattern, "clipped": clipped_pattern}.get(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("records", "predictions", "original", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--rule", choices=("model", "length", "equal"), default="model")
    parser.add_argument("--save-patterns", type=Path)
    args = parser.parse_args()
    preds, results = by_id(args.predictions), by_id(args.original)
    with args.records.open() as stream:
        rows = list(map(json.loads, islice(stream, 500)))
    if list(results) != [r["id"] for r in rows] or set(preds) != set(results):
        raise ValueError("Validation IDs differ")
    selected = [r for r in rows if results[r["id"]].get("solver", {}).get("reason") == "moved_too_much"][
        : args.limit
    ]
    if len(selected) != args.limit:
        raise ValueError("Too few budget rejections")
    if args.save_patterns:
        args.save_patterns.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", buffering=1) as stream:
        for r in selected:
            try:
                result, pattern = probe(r, preds[r["id"]]["text"], 5.0, args.rule)
                if args.save_patterns and pattern is not None:
                    digest = hashlib.sha256(r["id"].encode()).hexdigest()
                    dest = args.save_patterns / (digest + ".json")
                    with dest.open("x") as artifact:
                        json.dump(pattern.to_json(), artifact)
                    result["pattern"] = dest.name
            except (ValueError, KeyError, RuntimeError, ArithmeticError, TypeError, IndexError) as exc:
                result = {"failure": str(exc)}
            print(json.dumps(dict(id=r["id"], **result)), file=stream)


if __name__ == "__main__":
    main()
