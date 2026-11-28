"""Minimum-displacement repair with explicit seam-line tolerances and per-point budgets."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from compare_visible_repairs import full_prediction, require_topology
from scipy.optimize import minimize
from score_repair_geometry import samples, score
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig
from sewable.solver.engine import Problem, assemble
from sewable.solver.solve import _degenerate_edges


def localized(pattern, graph, norm, seam_band_mm):
    cfg = SolverConfig(max_move_mm=5.0, move_budget="fail")
    prob = Problem(pattern, graph, cfg)
    ix = prob.vidx
    cols = np.arange(ix.n_free)
    rows = prob.rows()
    signature = [(r.cid, r.kind, r.label) for r in rows]
    soft = np.array([r.kind == "soft" for r in rows], dtype=bool)
    equality = np.array([r.kind == "hard" for r in rows], dtype=bool)
    weights = np.array([r.weight for r in rows])[soft]
    limits = []
    for row in rows:
        relation = prob.by_id[row.cid]
        if relation.type == "gather":
            limits.append(seam_band_mm * float(relation.args["r"]))
        elif relation.type == "seam_equal":
            limits.append(seam_band_mm)
        else:
            limits.append(cfg.tol_mm / 2)
    limits = np.asarray(limits)
    radius = cfg.max_move_mm - 1e-5
    # The optimizer calls several functions at the same point. Evaluate the Jacobian once per point.
    previous = None

    def state(x):
        nonlocal previous
        if previous is None or not np.array_equal(previous[0], x):
            prob.set_x(x)
            rs = prob.rows()
            if [(r.cid, r.kind, r.label) for r in rs] != signature:
                raise ValueError("Constraint row layout changed during optimization")
            previous = (
                x.copy(),
                np.array([r.value for r in rs]),
                assemble(prob, rs, cols),
                ix.full_from_x(x) - prob.X_orig,
            )
        return previous[1:]

    def objective(x):
        v, J, diff = state(x)
        sq = (diff * diff).sum(axis=1)
        if norm == "group_l1":
            denominator = np.sqrt(sq + 0.1**2)
            displacement = (denominator - 0.1).sum()
            grad = diff / denominator[:, None]
        else:
            displacement = 0.5 * sq.sum()
            grad = diff
        derivative = (weights * v[soft]) @ J[soft]
        for k, slot in enumerate(ix.slot_cols):
            derivative[slot] += grad[k] @ ix.slot_B[k]
        return float(displacement + 0.5 * np.dot(weights, v[soft] ** 2)), derivative

    def conditions(x):
        v, _, diff = state(x)
        return np.r_[
            limits[~soft] - v[~soft], limits[equality] + v[equality], radius**2 - (diff * diff).sum(axis=1)
        ]

    def condition_jac(x):
        _, J, diff = state(x)
        balls = np.zeros((ix.n_slots, ix.n_free))
        for k, slot in enumerate(ix.slot_cols):
            balls[k, slot] = -2 * diff[k] @ ix.slot_B[k]
        return np.vstack((-J[~soft], J[equality], balls))

    start = prob.x.copy()
    opt = minimize(
        objective,
        start,
        jac=True,
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": conditions, "jac": condition_jac}],
        options={"ftol": 1e-7, "maxiter": 100},
    )
    slack = float(np.min(conditions(opt.x)))
    prob.set_x(opt.x)
    moved = float(prob.displacement().max())
    # Measure any eliminated mirror/equation defects in the original full graph.
    residuals, _, _ = prob.residual_report()
    mirrors = [abs(residuals[c.id]) for c in prob.solver_cs if c.type == "mirror"]
    valid = (
        slack >= -1e-5
        and moved <= cfg.max_move_mm
        and max(mirrors, default=0) < cfg.tol_mm
        and not _degenerate_edges(prob.pattern, cfg.min_edge_mm, pattern)
    )
    info = {
        "feasible": bool(valid),
        "max_move_mm": moved,
        "worst_slack": slack,
        "iterations": int(opt.nit),
        "optimizer": str(opt.message),
    }
    return (prob.pattern if valid else pattern), info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "clean", "predictions", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--rule", choices=("model", "length", "equal"), default="model")
    ap.add_argument("--arm", nargs=2, metavar=("NORM", "BAND_MM"), action="append", required=True)
    args = ap.parse_args()
    if args.skip < 0 or args.limit < 1 or args.skip + args.limit > 500:
        ap.error("Select a contiguous subset of the first 500 validation garments")
    arms = [(norm, float(band)) for norm, band in args.arm]
    if any(norm not in ("quadratic", "group_l1") or not 0 < band <= 1 for norm, band in arms):
        raise ValueError("Invalid norm or seam-line tolerance")
    preds = by_id(args.predictions)
    with args.records.open() as f, args.clean.open() as g:
        rows = list(map(json.loads, islice(f, args.skip, args.skip + args.limit)))
        clean = list(map(json.loads, islice(g, args.skip, args.skip + args.limit)))
    if len(rows) != args.limit or [r["id"] for r in rows] != [r["id"] for r in clean]:
        raise ValueError("Incomplete paired input")
    with args.out.open("x", buffering=1) as out:
        for r, c in zip(rows, clean):
            target = r["messages"][-1]["content"][0]["text"]
            if target != c["messages"][-1]["content"][0]["text"]:
                raise ValueError("Reference declarations differ")
            geom = r["geometry_text"]
            raw, oracle, ir = text_to_pattern(target, geometry_text=geom)
            clean_pattern, _, ic = text_to_pattern(target, geometry_text=c["geometry_text"])
            if schema_violations(ir + ic):
                raise ValueError("Invalid program reference")
            raw_points = samples(raw)
            original = score(raw, clean_pattern, raw_points, oracle)
            row = {"id": r["id"], "raw": original, "arms": {}}
            for norm, band in arms:
                try:
                    proposal = full_prediction(preds[r["id"]]["text"], json.loads(geom)["stitches"], args.rule)
                    p, g, issues = text_to_pattern(json.dumps(proposal), geometry_text=geom)
                    if schema_violations(issues):
                        raise ValueError(str(issues))
                    require_topology(raw, p)
                    candidate, info = localized(p, g, norm, band)
                    scores = score(candidate if info["feasible"] else raw, clean_pattern, raw_points, oracle)
                except (KeyError, ValueError, RuntimeError, ArithmeticError, TypeError, IndexError) as exc:
                    info, scores = {"feasible": False, "failure": str(exc)}, original
                row["arms"][f"{norm}_{band:g}"] = dict(
                    info, geometry=scores, joint=bool(info["feasible"] and scores["checks_pass"])
                )
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    main()
