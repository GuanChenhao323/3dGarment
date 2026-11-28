"""Follow the deployed clean/sparse repair decision into the same prescribed gather edit."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import training_bands
from compare_visible_repairs import full_prediction, require_topology
from edit_localized_patterns import edit
from evaluate_paired_repair_evidence import EPS, effects
from paired_panel_prior import lookup, read_pairs
from panel_shape_prior import load_models
from repair_with_seam_evidence import repair
from score_paired_replication import PRIMARY
from score_repair_chain import paired
from score_repair_geometry import samples, score
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern


def edited_outline(start, graph, oracle, target, raw, intended):
    trial, edited = edit(start, graph, oracle, target, raw)
    mae = None
    if trial["propagated"] and intended is not None:
        require_topology(intended, edited[5])
        mae = float(
            np.linalg.norm(samples(edited[5]) - samples(intended), axis=1).mean()
        )
    return {"propagated": trial["propagated"], "edited_mae_mm": mae}


def evaluate(a):
    clean, sparse = [by_id(p, 500) for p in (a.clean, a.sparse)]
    pred, repairs, edits, archive = [
        by_id(p) for p in (a.predictions, a.repairs, a.chain, a.edit_archive)
    ]
    ids = [gid for gid in repairs if gid in edits]
    if (
        list(clean) != list(sparse)
        or set(pred) != set(clean)
        or list(clean)[12:] != list(repairs)
        or len(clean) != 500
        or len(ids) != 315
        or len(edits) != 324
        or list(edits) != list(archive)
        or [gid for gid in edits if gid in repairs] != ids
    ):
        raise ValueError("Expected the 315 post-pilot gather designs in frozen order")
    base = load_models(a.prior)["conditional"]
    pairs, bands = read_pairs(a.partner_prior), training_bands(a.bands, "keyed")
    with a.out.open("x", buffering=1) as out:
        for gid in ids[: a.limit]:
            target, twin = edits[gid], repairs[gid]
            eligible = {p: effects(twin, p)[PRIMARY] for p in ("original", "partner")}
            row = {"id": gid, "paired_repair": eligible, "edits": {}}
            if any(eligible.values()):
                if "failure" in target:
                    failed = {"propagated": False, "edited_mae_mm": None}
                    row.update(raw_edit=failed, edit_failure=target["failure"])
                    row["edits"] = {p: failed for p, ok in eligible.items() if ok}
                    print(json.dumps(row), file=out)
                    continue
                # Clean geometry and program declarations are used only for scoring.
                geom = sparse[gid]["geometry_text"]
                geometry = json.loads(geom)
                label = clean[gid]["messages"][-1]
                if label != sparse[gid]["messages"][-1]:
                    raise ValueError("Different program declarations")
                truth = label["content"][0]["text"]
                raw, oracle, issues = text_to_pattern(truth, geometry_text=geom)
                ref, ref_graph, other = text_to_pattern(
                    truth, geometry_text=clean[gid]["geometry_text"]
                )
                prediction = pred[gid]["text"]
                graph_json = full_prediction(prediction, geometry["stitches"], a.rule)
                decoded, graph, more = text_to_pattern(
                    json.dumps(graph_json), geometry_text=geom
                )
                if schema_violations(issues + other + more):
                    raise ValueError("Repair-passing case has an invalid edit graph")
                require_topology(raw, decoded)
                expected, intended = edit(ref, ref_graph, ref_graph, target, ref)
                if expected != archive[gid]["clean_edit"]:
                    raise ValueError("Clean reference edit did not reproduce")
                ref5 = intended[5] if expected["propagated"] else None
                row["clean_editable"] = expected["propagated"]
                row["raw_edit"] = edited_outline(
                    decoded, graph, oracle, target, decoded, ref5
                )
                raw_archive = target.get("stages", {}).get("raw", {}).get("edit")
                if (
                    raw_archive is not None
                    and raw_archive["propagated"] != row["raw_edit"]["propagated"]
                ):
                    raise ValueError("Raw edit did not reproduce")
                for policy, ok in eligible.items():
                    if not ok:
                        continue
                    model = (
                        base
                        if policy == "original"
                        else lookup(geometry, base, pairs, "attributed")[0]
                    )
                    result, decision = repair(geom, prediction, a.rule, model, bands)
                    metrics = score(result, ref, samples(raw), oracle)
                    old = twin["sparse"]["policies"][policy]
                    if (
                        old["choice"] != decision["choice"]
                        or not metrics["checks_pass"]
                        or abs(metrics["mae_mm"] - old["mae_mm"]) > EPS
                    ):
                        raise ValueError("Routed repair did not reproduce")
                    row["edits"][policy] = edited_outline(
                        result, graph, oracle, target, decoded, ref5
                    )
            print(json.dumps(row, allow_nan=False), file=out)


def endpoints(row, policy):
    ok = row["paired_repair"][policy]
    edited = row["edits"].get(policy, {})
    passed = bool(edited.get("propagated"))
    measured = edited.get("edited_mae_mm")
    raw = row.get("raw_edit", {})
    common = measured is not None and raw.get("edited_mae_mm") is not None
    return {
        "paired_repair": ok,
        "also_edit_propagated": ok and passed,
        "also_reference_editable": ok and measured is not None,
        "also_edited_mae_le_0.25_mm": ok and measured is not None and measured <= 0.25,
        "also_raw_edit_failed": ok and passed and not raw["propagated"],
        "also_raw_and_clean_edits_propagated": common,
        "also_beats_propagated_raw_edit": common
        and measured < raw["edited_mae_mm"] - EPS,
        "also_worse_than_propagated_raw_edit": common
        and measured > raw["edited_mae_mm"] + EPS,
    }


def summarize(a):
    arms = {rule: by_id(getattr(a, rule)) for rule in ("model", "length")}
    ids = list(arms["model"])
    if len(ids) != 315 or list(arms["length"]) != ids:
        raise ValueError("Incomplete matched gather roster")
    vals, counts = {}, {}
    for rule, rows in arms.items():
        for policy in ("original", "partner"):
            key = policy + "_" + rule
            flags = [endpoints(row, policy) for row in rows.values()]
            vals[key] = {k: np.array([f[k] for f in flags]) for k in flags[0]}
            counts[key] = {k: int(v.sum()) for k, v in vals[key].items()}
    ref = vals["partner_model"]
    draws = np.random.default_rng(0).integers(len(ids), size=(5000, len(ids)))
    comparisons = {
        arm: {k: paired(ref[k], v, draws) for k, v in flags.items()}
        for arm, flags in vals.items()
        if arm != "partner_model"
    }
    transitions = Counter()
    for r in arms["model"].values():
        states = []
        for policy in ("original", "partner"):
            if not r["paired_repair"][policy]:
                states.append("ineligible")
            else:
                states.append(
                    "propagated" if r["edits"][policy]["propagated"] else "failed_edit"
                )
        transitions["_to_".join(states)] += 1
    matched = None
    if a.matched_targets:
        trace = json.loads(a.matched_targets.read_text())
        selected = {
            r["id"]
            for r in trace["cases"]
            if r["typed_and_numeric"] and r["clean_editable"]
        }
        if len(trace["cases"]) != trace["matched_target"] or len(
            {r["id"] for r in trace["cases"]}
        ) != len(trace["cases"]):
            raise ValueError("Duplicate or missing gather targets")
        keep = np.array([gid in selected for gid in ids])
        matched = {
            "n": int(keep.sum()),
            "counts": {
                arm: {k: int(v[keep].sum()) for k, v in flags.items()}
                for arm, flags in vals.items()
            },
        }
    with a.out.open("x") as out:
        json.dump(
            {
                "n": len(ids),
                "counts": counts,
                "partner_model_minus": comparisons,
                "model_transitions": transitions,
                "correct_mixed_intent_and_editable_reference": matched,
            },
            out,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    for name in (
        "clean",
        "sparse",
        "predictions",
        "repairs",
        "chain",
        "edit-archive",
        "prior",
        "partner-prior",
        "bands",
        "out",
    ):
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--rule", choices=("model", "length"), required=True)
    run.add_argument(
        "--limit", type=int, default=315, choices=range(1, 316), metavar="N"
    )
    summary = sub.add_parser("summarize")
    for name in ("model", "length", "out"):
        summary.add_argument("--" + name, type=Path, required=True)
    summary.add_argument(
        "--matched-targets",
        type=Path,
        help="Same-gather trace produced by trace_mixed_intent_edits.py with the v1 model",
    )
    args = parser.parse_args()
    (evaluate if args.action == "run" else summarize)(args)
