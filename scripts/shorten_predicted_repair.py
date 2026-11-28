"""Measure whether stopping earlier along a feasible repair protects the clean drafting geometry."""

import argparse
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import training_bands
from compare_visible_repairs import full_prediction
from evaluate_visual_repair_selection import passes
from panel_shape_prior import load_models
from repair_with_seam_evidence import repair
from score_repair_geometry import samples, score
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges
from sewable.solver.variables import VarIndex


def shorten(geom, pred, final):
    graph_obj = full_prediction(pred, json.loads(geom)["stitches"], "model")
    raw, graph, issues = text_to_pattern(json.dumps(graph_obj), geometry_text=geom)
    if schema_violations(issues):
        raise ValueError("Solver output without a valid input graph")
    index = VarIndex(raw, eliminate_mirror=False)
    start = index.read_full(raw)
    delta = index.read_full(final) - start
    if np.linalg.norm(delta, axis=1).max() > 5.00001:
        raise ValueError("Solver output exceeds the frozen movement budget")
    accepted = final
    alpha = 1.0
    half = None
    for step in range(1, 8):
        frac = step / 8
        if step > 4 and alpha < 1:
            break
        pattern = raw.copy()
        index.write_full(pattern, start + frac * delta)
        valid_geometry = not _degenerate_edges(pattern, SolverConfig().min_edge_mm, raw)
        if step == 4:
            half = pattern if valid_geometry else final
        if alpha == 1 and valid_geometry and passes(pattern, graph):
            accepted, alpha = pattern, frac
    return {"first_pass": accepted, "half": half}, alpha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in (
        "clean",
        "sparse",
        "clean-pred",
        "sparse-pred",
        "prior",
        "bands",
        "out",
    ):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--skip", type=int, required=True)
    parser.add_argument("--limit", type=int, required=True)
    args = parser.parse_args()
    if not (0 <= args.skip < 500 and 1 <= args.limit <= 500 - args.skip):
        parser.error("Expected a contiguous slice of the first 500 validation garments")
    views = ("clean", "sparse")
    data = {v: by_id(getattr(args, v), 500) for v in views}
    preds = {v: by_id(getattr(args, v + "_pred")) for v in views}
    ids = list(data["clean"])
    if (
        len(ids) != 500
        or list(data["sparse"]) != ids
        or any(not set(ids) <= p.keys() for p in preds.values())
    ):
        raise ValueError("Expected matched clean/sparse garments and predictions")
    prior = load_models(args.prior)["conditional"]
    bands = training_bands(args.bands, "keyed")
    with args.out.open("x", buffering=1) as stream:
        for gid in ids[args.skip : args.skip + args.limit]:
            row = {"id": gid}
            for view in views:
                rec = data[view][gid]
                geom, pred = rec["geometry_text"], preds[view][gid]["text"]
                final, decision = repair(geom, pred, "model", prior, bands)
                shortened, alpha = (
                    shorten(geom, pred, final)
                    if decision["choice"] == "solver"
                    else ({"first_pass": final, "half": final}, 1.0)
                )
                # Each selected pattern is fixed before accessing the program or the clean reference.
                clean = data["clean"][gid]
                if clean["messages"][-1] != rec["messages"][-1]:
                    raise ValueError("Mismatched program declarations")
                target = clean["messages"][-1]["content"][0]["text"]
                raw, oracle, i = text_to_pattern(target, geometry_text=geom)
                ref, _, j = text_to_pattern(
                    target, geometry_text=clean["geometry_text"]
                )
                if schema_violations(i + j):
                    raise ValueError("Invalid program reference")
                points = samples(raw)
                raw_score = score(raw, ref, points, oracle)
                measured = score(final, ref, points, oracle)
                policies = {"full": measured}
                for name, pat in shortened.items():
                    policies[name] = (
                        measured if pat is final else score(pat, ref, points, oracle)
                    )
                row[view] = {
                    "alpha": alpha,
                    "choice": decision["choice"],
                    "raw_pass": raw_score["checks_pass"],
                    "raw_error": raw_score["mae_mm"],
                    "policies": policies,
                }
            print(json.dumps(row, allow_nan=False), file=stream)


if __name__ == "__main__":
    main()
