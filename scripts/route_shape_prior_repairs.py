"""Decide whether to invoke a constrained solve using the predicted graph and a panel repair."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from compare_visible_repairs import full_prediction
from evaluate_visual_repair_selection import passes
from panel_shape_prior import load_models, proposal
from score_drape_cohort import paired
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern


def choose_inputs(record, predicted, lookup, rule):
    geo = record["geometry_text"]
    geometry = json.loads(geo)
    try:
        constraints = full_prediction(predicted["text"], geometry["stitches"], rule)
        raw, graph, issues = text_to_pattern(json.dumps(constraints), geometry_text=geo)
        if schema_violations(issues):
            return False, False
    except (ValueError, KeyError, IndexError, TypeError, ArithmeticError):
        return False, False
    shape, _ = proposal(raw, geometry, lookup)
    return passes(raw, graph), passes(shape, graph)


def summarize(cases, policy):
    raw = [r["candidates"]["raw"] for r in cases]
    selected = [r["candidates"][r["choices"][policy]] for r in cases]
    mae = [r["mae_mm"] for r in selected]
    baseline = [r["mae_mm"] for r in raw]
    return {
        "n": len(cases),
        "choices": dict(Counter(r["choices"][policy] for r in cases)),
        "program_passes": sum(r["checks_pass"] for r in selected),
        "joint": sum(
            r["checks_pass"] and r["mae_mm"] <= b + 1e-6
            for r, b in zip(selected, baseline, strict=True)
        ),
        "rescued": sum(
            r["checks_pass"] and not b["checks_pass"]
            for r, b in zip(selected, raw, strict=True)
        ),
        "lost": sum(
            b["checks_pass"] and not r["checks_pass"]
            for r, b in zip(selected, raw, strict=True)
        ),
        "mean_boundary_mm": float(np.mean(mae)),
        "boundary_vs_raw": paired(mae, baseline),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("records", "predictions", "prior", "direct", "solves", "out"):
        ap.add_argument("--" + k, type=Path, required=True)
    ap.add_argument("--rule", choices=("model", "length", "equal"), required=True)
    a = ap.parse_args()
    records, preds = by_id(a.records, 500), by_id(a.predictions)
    direct, solves = by_id(a.direct), by_id(a.solves)
    ids = list(records)[12:]
    if (
        len(ids) != 488
        or list(direct) != ids
        or list(solves) != ids
        or set(ids) - set(preds)
    ):
        raise ValueError("Unpaired post-pilot study")
    lookup = load_models(a.prior)["conditional"]
    cases = []
    for gid in ids:
        r = direct[gid]
        raw_ok, shape_ok = choose_inputs(records[gid], preds[gid], lookup, a.rule)
        strict = solves[gid]["arms"]["group_l1_0.98"]
        if abs(r["raw"]["mae_mm"] - solves[gid]["raw"]["mae_mm"]) > 1e-8:
            raise ValueError("Incompatible input geometry")
        accepted = bool(strict["feasible"])
        graph_gating = {"raw": raw_ok, "shape": shape_ok}
        fallback = "solver" if accepted else "raw"
        choices = {
            "raw": "raw",
            "shape": "shape",
            "unconditional_solver": fallback,
            "solver_else_shape": "solver" if accepted else "shape",
        }
        for order in (("raw", "shape"), ("shape", "raw")):
            early = next((x for x in order if graph_gating[x]), None)
            choices["_".join(order) + "_then_solver"] = early or fallback
            choices["_".join(order) + "_then_solver_else_shape"] = (
                early or choices["solver_else_shape"]
            )
        candidates = {
            k: {field: measure[field] for field in ("mae_mm", "checks_pass")}
            for k, measure in (
                ("raw", r["raw"]),
                ("shape", r["conditional"]),
                ("solver", strict["geometry"]),
            )
        }
        cases.append(
            {
                "id": gid,
                "admissible": graph_gating,
                "solver_feasible": accepted,
                "candidates": candidates,
                "choices": choices,
            }
        )
    summary = {p: summarize(cases, p) for p in cases[0]["choices"]}
    with a.out.open("x") as f:
        json.dump({"summary": summary, "cases": cases}, f, indent=2)


if __name__ == "__main__":
    main()
