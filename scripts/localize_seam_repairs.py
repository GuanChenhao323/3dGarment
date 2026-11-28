"""Minimum-displacement repair with explicit seam-line tolerances and per-point budgets."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import training_bands
from compare_visible_repairs import full_prediction, pair, require_topology
from scipy.optimize import minimize
from score_repair_geometry import samples, score
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig
from sewable.solver.engine import Problem, assemble
from sewable.solver.solve import _degenerate_edges


def added_band(c, row, bands):
    if c.type not in ("seam_equal", "ease", "gather") or bands is None:
        return 0.0, 0.0
    k = pair(c.args["a"], c.args["b"])
    reversed_side = int(tuple(c.args["a"]) == k[1])
    lo, hi = bands.get(
        (k, c.type, 0 if c.type == "seam_equal" else reversed_side), (0.0, 0.0)
    )
    if c.type == "ease":
        return 0.0, lo if row.label == "lo" else hi
    if c.type == "seam_equal":
        return (hi, lo) if reversed_side else (lo, hi)
    return lo * c.args["r"], hi * c.args["r"]


def localized(
    pattern,
    graph,
    norm,
    seam_band_mm,
    soft_policy="target",
    support="free",
    clean=None,
    bands=None,
    calibrated_policy="interval",
):
    cfg = SolverConfig(
        max_move_mm=5.0, move_budget="fail", eliminate_mirror=support == "free"
    )
    prob = Problem(pattern, graph, cfg)
    ix = prob.vidx
    cols = np.arange(ix.n_free)
    rows = prob.rows()
    signature = [(r.cid, r.kind, r.label) for r in rows]
    soft = np.array([r.kind == "soft" for r in rows], dtype=bool)
    equality = np.array([r.kind == "hard" for r in rows], dtype=bool)
    weights = np.array([r.weight for r in rows])[soft]
    # During repair an existing soft dimension can either drive the solve toward its
    # prediction or resist changes relative to the initial, mirror-projected pattern.
    initial_soft = np.array([r.value for r in rows])[soft]
    if soft_policy == "ignore":
        weights = np.zeros_like(weights)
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
    lower, upper = limits.copy(), limits.copy()
    for i, row in enumerate(rows):
        lo, hi = added_band(prob.by_id[row.cid], row, bands)
        if calibrated_policy == "gate" and (
            row.value > upper[i] + hi
            or (row.kind == "hard" and -row.value > lower[i] + lo)
        ):
            continue
        lower[i] += lo
        upper[i] += hi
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
        soft_residual = v[soft] - initial_soft if soft_policy == "preserve" else v[soft]
        derivative = (weights * soft_residual) @ J[soft]
        for k, slot in enumerate(ix.slot_cols):
            derivative[slot] += grad[k] @ ix.slot_B[k]
        return float(displacement + 0.5 * np.dot(weights, soft_residual**2)), derivative

    def conditions(x):
        v, _, diff = state(x)
        return np.r_[
            upper[~soft] - v[~soft],
            lower[equality] + v[equality],
            radius**2 - (diff * diff).sum(axis=1),
        ]

    def condition_jac(x):
        _, J, diff = state(x)
        balls = np.zeros((ix.n_slots, ix.n_free))
        for k, slot in enumerate(ix.slot_cols):
            balls[k, slot] = -2 * diff[k] @ ix.slot_B[k]
        return np.vstack((-J[~soft], J[equality], balls))

    start = prob.x.copy()
    bounds = None
    locked = np.zeros(ix.n_slots, dtype=bool)
    if support == "oracle":
        # The optimizer sees a binary support mask. Coordinates and displacement
        # directions of the clean reference are used only to construct this mask.
        locked = np.linalg.norm(ix.read_full(clean) - prob.X_orig, axis=1) <= 1e-6
        bounds = [(None, None)] * len(start)
        for slot in np.flatnonzero(locked):
            for col in ix.slot_cols[slot]:
                bounds[col] = (start[col], start[col])
        free = ix.cols_of_slots(np.flatnonzero(~locked))
        dependencies = prob.deps()
        fixed_violations = [
            {
                "id": r.cid,
                "type": prob.by_id[r.cid].type,
                "row": r.label,
                "excess_mm": excess,
            }
            for r, lo, hi in zip(rows, lower, upper, strict=True)
            for excess in [
                max(r.value - hi, -r.value - lo) if r.kind == "hard" else r.value - hi
            ]
            if r.kind != "soft"
            and excess > 1e-5
            and dependencies[r.cid]
            and dependencies[r.cid].isdisjoint(free)
        ]
        if fixed_violations:
            return pattern, {
                "feasible": False,
                "locked_slots": int(locked.sum()),
                "fixed_row_violations": fixed_violations,
            }
    opt = minimize(
        objective,
        start,
        jac=True,
        bounds=bounds,
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": conditions, "jac": condition_jac}],
        options={"ftol": 1e-7, "maxiter": 100},
    )
    slack = float(np.min(conditions(opt.x)))
    prob.set_x(opt.x)
    moved = float(prob.displacement().max())
    if np.any(prob.displacement()[locked] > 1e-7):
        raise ValueError("Known-support solve moved a locked point")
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
        "iterations": int(getattr(opt, "nit", 0)),
        "locked_slots": int(locked.sum()),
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
    ap.add_argument(
        "--arm", nargs=2, metavar=("NORM", "BAND_MM"), action="append", required=True
    )
    ap.add_argument(
        "--soft-policy", choices=("target", "preserve", "ignore"), default="target"
    )
    ap.add_argument(
        "--support",
        choices=("free", "explicit", "oracle"),
        default="free",
        help="Use explicit mirror rows for both unrestricted and oracle-mask comparisons",
    )
    ap.add_argument(
        "--graph-source", choices=("prediction", "declaration"), default="prediction"
    )
    ap.add_argument("--calibration", type=Path, help="Training-only residual quantiles")
    ap.add_argument("--band-source", choices=("keyed", "pooled"), default="keyed")
    ap.add_argument(
        "--calibrated-policy", choices=("interval", "gate"), default="interval"
    )
    args = ap.parse_args()
    if args.skip < 0 or args.limit < 1 or args.skip + args.limit > 500:
        ap.error("Select a contiguous subset of the first 500 validation garments")
    arms = [(norm, float(band)) for norm, band in args.arm]
    if any(
        norm not in ("quadratic", "group_l1") or not 0 < band <= 1
        for norm, band in arms
    ):
        raise ValueError("Invalid norm or seam-line tolerance")
    preds = by_id(args.predictions)
    bands = (
        training_bands(args.calibration, args.band_source) if args.calibration else None
    )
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
            clean_pattern, _, ic = text_to_pattern(
                target, geometry_text=c["geometry_text"]
            )
            if schema_violations(ir + ic):
                raise ValueError("Invalid program reference")
            raw_points = samples(raw)
            original = score(raw, clean_pattern, raw_points, oracle)
            row = {
                "id": r["id"],
                "raw": original,
                "arms": {},
                "soft_policy": args.soft_policy,
                "support": args.support,
                "graph_source": args.graph_source,
            }
            if args.calibration:
                row.update(
                    band_source=args.band_source,
                    calibrated_policy=args.calibrated_policy,
                )
            for norm, band in arms:
                try:
                    source = target
                    if args.graph_source == "prediction":
                        proposal = full_prediction(
                            preds[r["id"]]["text"],
                            json.loads(geom)["stitches"],
                            args.rule,
                        )
                        source = json.dumps(proposal)
                    p, g, issues = text_to_pattern(source, geometry_text=geom)
                    if schema_violations(issues):
                        raise ValueError(str(issues))
                    require_topology(raw, p)
                    candidate, info = localized(
                        p,
                        g,
                        norm,
                        band,
                        args.soft_policy,
                        args.support,
                        clean_pattern,
                        bands,
                        args.calibrated_policy,
                    )
                    scores = score(
                        candidate if info["feasible"] else raw,
                        clean_pattern,
                        raw_points,
                        oracle,
                    )
                except (
                    KeyError,
                    ValueError,
                    RuntimeError,
                    ArithmeticError,
                    TypeError,
                    IndexError,
                ) as exc:
                    info, scores = {"feasible": False, "failure": str(exc)}, original
                row["arms"][f"{norm}_{band:g}"] = dict(
                    info,
                    geometry=scores,
                    joint=bool(info["feasible"] and scores["checks_pass"]),
                )
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    main()
