"""Compare graph-guided repairs with a cross-panel target and the original single-panel target."""

import argparse
import json
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import training_bands
from evaluate_paired_repair_evidence import effects
from paired_panel_prior import lookup, read_pairs
from panel_shape_prior import load_models, restore, topology
from repair_with_seam_evidence import repair
from score_paired_replication import NEW_FAILURE, PRIMARY
from score_repair_chain import paired
from score_repair_geometry import samples, score
from trace_sparse_repairs import by_id

from sewable.gen.schema import schema_violations, text_to_pattern


def same_proposal(geom, base, model):
    for panel in geom["panels"]:
        key = topology(panel)
        if base.get(key) is model.get(key):
            continue
        left, right = [
            restore(panel, m[key]) if key in m else panel["verts"]
            for m in (base, model)
        ]
        if not np.array_equal(left, right):
            return False
    return True


def run(a):
    base = load_models(a.base)["conditional"]
    pairs, bands = read_pairs(a.pairs), training_bands(a.bands, "keyed")
    records = [by_id(p, 500) for p in (a.clean, a.sparse)]
    predictions = [by_id(p) for p in (a.clean_predictions, a.sparse_predictions)]
    source = json.loads(a.archive.read_text())["cases"]
    if (
        len(source) != 488
        or [r["id"] for r in source] != list(records[0])[12:]
        or any(list(t) != list(records[0]) for t in records)
        or any(set(t) != set(records[0]) for t in predictions)
    ):
        raise ValueError("Input rosters must match the frozen views")
    with a.out.open("x", buffering=1) as out:
        for idx, previous in enumerate(source[: a.limit]):
            gid = previous["id"]
            case = {"id": gid}
            for view, recs, preds in zip(
                ("clean", "sparse"), records, predictions, strict=True
            ):
                g = recs[gid]["geometry_text"]
                obj = json.loads(g)
                active, _ = lookup(obj, base, pairs, a.method)
                same = same_proposal(obj, base, active)
                old = previous[view]
                cmp = old["policies"]["shape_or_calibrated_seam"]
                result = cmp
                if not same or idx < 8:
                    q, meta = repair(g, preds[gid]["text"], a.rule, active, bands)
                    truth = records[0][gid]["messages"][-1]
                    if recs[gid]["messages"][-1] != truth:
                        raise ValueError("Inconsistent reference declarations")
                    text = truth["content"][0]["text"]
                    raw, oracle, issues = text_to_pattern(text, geometry_text=g)
                    clean, _, other = text_to_pattern(
                        text, geometry_text=records[0][gid]["geometry_text"]
                    )
                    if schema_violations(issues + other):
                        raise ValueError("Invalid reference")
                    points = samples(raw)
                    input_score = score(raw, clean, points, oracle)
                    if (
                        input_score["checks_pass"] != old["raw_pass"]
                        or abs(input_score["mae_mm"] - old["raw_error"]) > 1e-8
                    ):
                        raise ValueError("Archived raw geometry differs")
                    measured = score(q, clean, points, oracle)
                    result = {
                        "mae_mm": measured["mae_mm"],
                        "choice": meta["choice"],
                        "checks_pass": measured["checks_pass"],
                    }
                    if same and (
                        result["choice"] != cmp["choice"]
                        or result["checks_pass"] != cmp["checks_pass"]
                        or abs(result["mae_mm"] - cmp["mae_mm"]) > 1e-6
                    ):
                        raise ValueError(
                            "Equivalent proposal failed to reproduce the baseline"
                        )
                case[view] = {
                    "raw_pass": old["raw_pass"],
                    "raw_error": old["raw_error"],
                    "same_proposal": same,
                    "policies": {"original": cmp, "partner": result},
                }
            print(json.dumps(case), file=out)


def summarize(a):
    cases = list(by_id(a.records).values())
    if len(cases) != 488:
        raise ValueError("Expected 488 matched post-pilot designs")
    result = {}
    for start in (0, 198):
        rows = cases[start:]
        scope = {}
        for key in (PRIMARY, NEW_FAILURE, "sparse_check_pass", "clean_unchanged"):
            items = [
                r
                for r in rows
                if key != NEW_FAILURE
                or r["clean"]["raw_pass"]
                and not r["sparse"]["raw_pass"]
            ]
            vals = [
                np.array([effects(r, p)[key] for r in items])
                for p in ("partner", "original")
            ]
            draws = np.random.default_rng(0).integers(
                len(items), size=(5000, len(items))
            )
            scope[key] = {
                "n": len(items),
                "partner": int(vals[0].sum()),
                "original": int(vals[1].sum()),
                **paired(*vals, draws),
            }
        result[start] = scope
    with a.out.open("x") as f:
        json.dump(result, f, indent=2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for cmd, fields in (
        ("summarize", ("records", "out")),
        (
            "run",
            (
                "clean",
                "sparse",
                "clean-predictions",
                "sparse-predictions",
                "base",
                "bands",
                "pairs",
                "archive",
                "out",
            ),
        ),
    ):
        q = sub.add_parser(cmd)
        for k in fields:
            q.add_argument("--" + k, type=Path, required=True)
        if cmd == "run":
            q.add_argument("--rule", choices=("model", "length"), required=True)
            q.add_argument(
                "--method",
                choices=("sewn", "cleaned", "attributed"),
                default="attributed",
            )
            q.add_argument("--limit", type=int, default=488)
    a = p.parse_args()
    if a.action == "run":
        if not 1 <= a.limit <= 488:
            p.error("Expected a valid 488-design subset")
        run(a)
    else:
        summarize(a)


if __name__ == "__main__":
    main()
