"""Replay identical absolute edits after bounded and localized repair, with a paired clean editing reference."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import full_prediction, require_topology
from localize_seam_repairs import localized
from panel_shape_prior import load_models, proposal
from probe_budget_feasibility import probe
from score_repair_geometry import samples, score
from trace_gather_edits import measure_edit
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern
from sewable.solver import SolverConfig, accepted, solve


def edit(p, g, oracle, reference, original):
    metrics, patterns = {}, {}
    try:
        measure_edit(
            p,
            g,
            oracle,
            reference["short"],
            reference["long"],
            reference["ratio"],
            reference["input_short_mm"],
            original=original,
            trial=metrics,
            edited=patterns,
        )
    except (
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        metrics.update(failure=str(exc), propagated=False)
    return metrics, patterns


def evaluate(
    record, clean_record, pred, reference, rule, deployed=None, shape_lookup=None
):
    target = record["messages"][-1]["content"][0]["text"]
    if record["messages"][-1] != clean_record["messages"][-1]:
        raise ValueError("Reference graphs differ across inputs")
    geom = record["geometry_text"]
    raw, oracle, issues = text_to_pattern(target, geometry_text=geom)
    clean, clean_graph, other = text_to_pattern(
        target, geometry_text=clean_record["geometry_text"]
    )
    if schema_violations(issues + other):
        raise ValueError("Reference decode failed")
    expected, intended = edit(clean, clean_graph, clean_graph, reference, clean)
    if deployed is not None:
        deployed["reference"] = {d: intended.get(d, clean) for d in (0, 5)}
    out = {"id": record["id"], "clean_edit": expected, "arms": {}}
    if "failure" in reference:
        out["failure"] = reference["failure"]
        if deployed is not None:
            for method in ("bounded", "localized"):
                deployed[method] = dict.fromkeys((0, 5), raw)
        return out
    graph = full_prediction(pred, json.loads(geom)["stitches"], rule)
    p, g, errs = text_to_pattern(json.dumps(graph), geometry_text=geom)
    if schema_violations(errs):
        raise ValueError("Previously decoded prediction no longer decodes")
    require_topology(raw, p)
    stage = reference["bounded"]
    bounded = p
    if stage == "standard":
        result = solve(p, g, SolverConfig(max_move_mm=5, move_budget="fail"))
        if not accepted(result):
            raise ValueError("Standard solve no longer accepts")
        bounded = result.pattern
    elif stage == "bounded":
        info, bounded = probe(record, pred, 5.0, rule)
        if info["selected"] not in ("optimized", "clipped") or bounded is None:
            raise ValueError("Missing bounded repair")
    elif stage != "raw":
        raise ValueError("Unknown stage")
    try:
        motion_target = (
            proposal(p, json.loads(geom), shape_lookup)[0]
            if shape_lookup is not None
            else None
        )
        restricted, info = localized(
            p, g, "group_l1", 0.98, motion_target=motion_target
        )
    except (
        KeyError,
        IndexError,
        ValueError,
        TypeError,
        RuntimeError,
        ArithmeticError,
    ) as exc:
        restricted, info = p, {"feasible": False, "failure": str(exc)}
    out["localization"] = info
    before = samples(raw)
    for name, start, feasible in (
        ("bounded", bounded, stage != "raw"),
        ("localized", restricted, info["feasible"]),
    ):
        geo = score(start, clean, before, oracle)
        trial, edited = edit(start, g, oracle, reference, p)
        if deployed is not None:
            deployed[name] = {d: edited.get(d, start) for d in (0, 5)}
        if (
            name == "bounded"
            and trial["propagated"] != reference["stages"][stage]["edit"]["propagated"]
        ):
            raise ValueError("Archived bounded edit did not reproduce")
        joint = bool(feasible and geo["checks_pass"] and trial["propagated"])
        arm = {
            "accepted_repair": feasible,
            "pre_edit_geometry": geo,
            "edit": trial,
            "repair_then_edit": joint,
        }
        if expected["propagated"] and trial["propagated"]:
            for delta in (0, 5):
                require_topology(intended[delta], edited[delta])
                residual = samples(edited[delta]) - samples(intended[delta])
                arm[f"clean_reference_mae_{delta}_mm"] = float(
                    np.linalg.norm(residual, axis=1).mean()
                )
        out["arms"][name] = arm
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "clean", "predictions", "chain", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    ap.add_argument("--rule", required=True, choices=("model", "length", "equal"))
    ap.add_argument("--limit", default=324, type=int)
    ap.add_argument("--shape-prior", type=Path)
    ap.add_argument("--partner-prior", type=Path)
    args = ap.parse_args()
    shape_lookup = (
        load_models(args.shape_prior)["conditional"] if args.shape_prior else None
    )
    if args.partner_prior:
        from paired_panel_prior import lookup, read_pairs

        if shape_lookup is None:
            ap.error("A partner prior requires the single-panel prior")
        pairs = read_pairs(args.partner_prior)
    source, clean = by_id(args.records, 500), by_id(args.clean, 500)
    preds, chain = by_id(args.predictions), by_id(args.chain)
    if (
        not 1 <= args.limit <= 324
        or len(chain) != 324
        or list(clean) != list(source)
        or list(chain) != [g for g in source if g in chain]
        or len(source) != 500
        or set(preds) != set(source)
    ):
        raise ValueError("Invalid paired cohort")
    with args.out.open("x", buffering=1) as out:
        for gid in list(chain)[: args.limit]:
            active = shape_lookup
            if args.partner_prior:
                active, _ = lookup(
                    json.loads(source[gid]["geometry_text"]),
                    shape_lookup,
                    pairs,
                    "attributed",
                )
            row = evaluate(
                source[gid],
                clean[gid],
                preds[gid]["text"],
                chain[gid],
                args.rule,
                shape_lookup=active,
            )
            if args.shape_prior:
                row["shape_prior"] = "conditional"
            if args.partner_prior:
                row["partner_method"] = "attributed"
            print(json.dumps(row), file=out)


if __name__ == "__main__":
    main()
