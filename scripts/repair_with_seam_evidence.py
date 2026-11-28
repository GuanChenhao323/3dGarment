"""Repair a supplied garment with a predicted graph, conditional panel prior and training-only seam bands."""

import argparse
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import lengths, relations, residual, training_bands
from compare_visible_repairs import full_prediction
from evaluate_visual_repair_selection import passes
from export_repair_spec import native_edges
from localize_seam_repairs import localized
from panel_shape_prior import load_models, proposal

from sewable.gen.schema import schema_violations, text_to_pattern

DECODE_ERRORS = (ValueError, KeyError, IndexError, TypeError, ArithmeticError)


def seam_evidence(geometry_text, prediction_text, rule, bands):
    stitches = json.loads(geometry_text)["stitches"]
    inferred_graph = None
    try:
        inferred_graph = full_prediction(prediction_text, stitches, rule)
        inferred = relations(json.dumps(inferred_graph))
    except DECODE_ERRORS:
        inferred = {}
    peak = adjusted = 0.0
    covered = 0
    for pair, sides in lengths({"geometry_text": geometry_text}).items():
        if len(inferred.get(pair, [])) != 1:
            continue
        try:
            key, diff = residual(pair, sides, inferred[pair][0])
        except DECODE_ERRORS:
            continue
        if not np.isfinite(diff):
            continue
        peak = max(peak, abs(diff))
        if key in bands:
            low, high = bands[key]
            adjusted = max(adjusted, diff - high, -low - diff)
            covered += 1
    return inferred_graph, {
        "peak_mm": peak,
        "excess_outside_training_mm": adjusted,
        "supported_seams": covered,
    }


def repair(
    geometry_text, prediction_text, rule, prior, bands, *, require_evidence=True
):
    geometry = json.loads(geometry_text)
    declarations, evidence = seam_evidence(geometry_text, prediction_text, rule, bands)
    raw = graph = None
    if declarations is not None:
        try:
            raw, graph, issues = text_to_pattern(
                json.dumps(declarations), geometry_text=geometry_text
            )
            if schema_violations(issues):
                raw = graph = None
        except DECODE_ERRORS:
            raw = graph = None
    if raw is None:
        neutral = {
            "constraints": [["seam_equal", s[0], s[1]] for s in geometry["stitches"]],
            "quantities": [],
        }
        raw, _, issues = text_to_pattern(
            json.dumps(neutral), geometry_text=geometry_text
        )
        if schema_violations(issues):
            raise ValueError("Cannot decode supplied panel geometry")
    shape, stats = proposal(raw, geometry, prior)
    triggered = bool(
        stats["moved_vertices"] or evidence["excess_outside_training_mm"] > 3
    )
    meta = {
        **evidence,
        **stats,
        "decoded_graph": graph is not None,
        "triggered": triggered,
    }
    if require_evidence and not triggered:
        return raw, {**meta, "choice": "raw", "reason": "no_damage_evidence"}
    if graph is None:
        return shape, {**meta, "choice": "shape", "reason": "undecodable_graph"}
    if passes(shape, graph):
        return shape, {**meta, "choice": "shape", "reason": "shape_satisfies_graph"}
    if passes(raw, graph):
        return raw, {**meta, "choice": "raw", "reason": "input_satisfies_graph"}
    try:
        candidate, info = localized(raw, graph, "group_l1", 0.98, motion_target=shape)
    except (
        ValueError,
        KeyError,
        IndexError,
        TypeError,
        ArithmeticError,
        RuntimeError,
    ) as exc:
        return shape, {
            **meta,
            "choice": "shape",
            "reason": "solver_failure",
            "failure": str(exc),
        }
    if info["feasible"]:
        return candidate, {**meta, "choice": "solver", "reason": "feasible_solve"}
    return shape, {**meta, "choice": "shape", "reason": "solver_infeasible"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("geometry", "prediction", "prior", "bands", "native", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--rule", choices=("model", "length", "equal"), default="model")
    p.add_argument("--partner-prior", type=Path)
    p.add_argument(
        "--partner-method",
        choices=("sewn", "cleaned", "attributed"),
        default="attributed",
    )
    a = p.parse_args()
    geometry = a.geometry.read_text()
    prior = load_models(a.prior)["conditional"]
    if a.partner_prior:
        from paired_panel_prior import lookup, read_pairs

        prior, _ = lookup(
            json.loads(geometry), prior, read_pairs(a.partner_prior), a.partner_method
        )
    pattern, decision = repair(
        geometry,
        a.prediction.read_text(),
        a.rule,
        prior,
        training_bands(a.bands, "keyed"),
    )
    spec, error = native_edges(json.loads(a.native.read_text()), pattern)
    with a.out.open("x") as out:
        json.dump(spec, out)
    print(json.dumps({**decision, "native_roundtrip_mm": error}))


if __name__ == "__main__":
    main()
