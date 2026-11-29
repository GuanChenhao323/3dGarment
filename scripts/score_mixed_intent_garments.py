"""Score new equal-seam failures and valid unequal gathers on the same damaged garment."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import lengths, relations
from compare_visible_repairs import length_relation
from score_repair_chain import paired
from trace_sparse_repairs import by_id, seam_checks

from sewable.check import check_pattern
from sewable.gen.schema import schema_violations, text_to_pattern


def grades(row, truth):
    p, g, issues = text_to_pattern(truth, geometry_text=row["geometry_text"])
    if schema_violations(issues):
        raise ValueError("Invalid reference decode")
    return p, seam_checks(check_pattern(p, g).to_json()["items"])


def prediction(text):
    try:
        return relations(text)
    except (KeyError, TypeError, ValueError, IndexError):
        return {}


def cohort(clean, damaged, strata=None):
    target = clean["messages"][-1]
    if target != damaged["messages"][-1]:
        raise ValueError("Ground-truth program changed")
    truth = target["content"][0]["text"]
    p, c = grades(clean, truth)
    v = (
        c
        if clean["geometry_text"] == damaged["geometry_text"]
        else grades(damaged, truth)[1]
    )
    visible = lengths(damaged)
    if (
        set(visible) != set(lengths(clean))
        or set(c) != set(v)
        or set(c) != set(visible)
    ):
        raise ValueError("Mismatch in known stitch pairs")
    labels = relations(truth)
    eq, gathers = [], []
    for k, s in c.items():
        if len(labels[k]) != 1 or s["status"] == "fail":
            continue
        rel = labels[k][0]
        if rel[0] == "seam_equal" and v[k]["status"] == "fail":
            eq.append(k)
        if rel[0] == "gather":
            a, b = tuple(rel[1]), tuple(rel[2])
            la, lb = p.edge(a).length(), p.edge(b).length()
            if la - lb > 1:
                case = (k, a, la, lb)
                failed = v[k]["status"] == "fail"
                if strata is not None:
                    strata["newly_failed" if failed else "still_valid"].append(case)
                if not failed and abs(visible[k][0] - visible[k][1]) > 1:
                    gathers.append(case)
    return eq, gathers, visible


def score(eq, gathers, rels):
    flags = Counter()
    for k in eq:
        choices = rels.get(k, [])
        label = choices[0][0] if len(choices) == 1 else "missing_or_multiple"
        flags["equal_" + label] += 1
    for k, long, la, lb in gathers:
        choices = rels.get(k, [])
        label = choices[0][0] if len(choices) == 1 else "missing_or_multiple"
        flags["gather_" + label] += 1
        if label == "gather":
            r = choices[0]
            try:
                factor = float(r[3])
                valid = (
                    tuple(r[1]) == long
                    and np.isfinite(factor)
                    and factor > 1
                    and abs(la / factor - lb) <= 3
                )
            except (IndexError, TypeError, ValueError, OverflowError):
                valid = False
            flags["gather_numeric_correct"] += int(valid)
    eq_ok = flags["equal_seam_equal"] == len(eq)
    return {
        "seams": flags,
        "all_typed": eq_ok and flags["gather_gather"] == len(gathers),
        "all_typed_and_numeric": eq_ok
        and flags["gather_numeric_correct"] == len(gathers),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clean", "damaged", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--arm",
        nargs=2,
        action="append",
        required=True,
        metavar=("NAME", "PREDICTIONS"),
    )
    p.add_argument("--reference-arm", required=True)
    p.add_argument(
        "--verify-view",
        type=Path,
        help="Match damaged geometry and clean-reference vocabulary to the prediction input digest",
    )
    p.add_argument(
        "--damage-strata",
        action="store_true",
        help="Also score all previously valid unequal gathers by whether corruption invalidated the program check",
    )
    p.add_argument(
        "--roster",
        type=Path,
        help="Score a separately registered set of 500 validation garments",
    )
    a = p.parse_args()
    if a.roster:
        from evaluate_contextual_seam_lengths import selected_rows

        ids = set(json.loads(a.roster.read_text())["ids"])
        clean, view = (selected_rows(p, None, ids) for p in (a.clean, a.damaged))
    else:
        clean, view = by_id(a.clean, 500), by_id(a.damaged, 500)
    arms = {k: by_id(Path(f)) for k, f in a.arm}
    if a.verify_view:
        from infer_shared_construction_factors import view_identity

        source = json.loads(a.verify_view.read_text())
        if source != view_identity(view) or any(
            row["meta"].get("vocab", "sgsl-1") != source["vocab"]
            for row in clean.values()
        ):
            raise ValueError("Prediction input geometry or reference encoding differs")
    if (
        len(arms) != len(a.arm)
        or {"length", "program"} & arms.keys()
        or a.reference_arm not in arms
        or len(clean) != 500
        or list(clean) != list(view)
        or any(set(v) != set(clean) for v in arms.values())
    ):
        raise ValueError(
            "Expected matched 500-garment views and uniquely named comparators"
        )
    cases, stratified = [], []
    for gid, r in view.items():
        strata = {"newly_failed": [], "still_valid": []} if a.damage_strata else None
        eq, gathers, visible = cohort(clean[gid], r, strata)
        if strata is None and (not eq or not gathers):
            continue
        tables = {k: prediction(v[gid]["text"]) for k, v in arms.items()}
        tables["program"] = relations(clean[gid]["messages"][-1]["content"][0]["text"])
        tables["length"] = {k: [length_relation(*k, *ll)] for k, ll in visible.items()}
        if strata is not None:
            stratified.append(
                {
                    "id": gid,
                    "groups": {
                        name: {
                            "seams": len(seams),
                            "numeric_correct": {
                                method: score([], seams, rels)["seams"][
                                    "gather_numeric_correct"
                                ]
                                for method, rels in tables.items()
                            },
                        }
                        for name, seams in strata.items()
                    },
                }
            )
        if not eq or not gathers:
            continue
        cases.append(
            {
                "id": gid,
                "equal_pairs": eq,
                "gather_pairs": [g[0] for g in gathers],
                "arms": {k: score(eq, gathers, v) for k, v in tables.items()},
            }
        )
    if not cases and not (a.damage_strata and a.clean.samefile(a.damaged)):
        raise ValueError("No garments contain both challenges")
    table, comparisons = {}, {}
    draws = np.random.default_rng(0).integers(
        max(1, len(cases)), size=(5000, len(cases))
    )
    for arm in cases[0]["arms"] if cases else ():
        seam_counts = Counter()
        for r in cases:
            seam_counts.update(r["arms"][arm]["seams"])
        table[arm] = {"seams": seam_counts}
        comparisons[arm] = {}
        for k in ("all_typed", "all_typed_and_numeric"):
            v = np.array([r["arms"][arm][k] for r in cases])
            ref = np.array([r["arms"][a.reference_arm][k] for r in cases])
            table[arm][k] = int(v.sum())
            comparisons[arm][k] = paired(ref, v, draws)
    with a.out.open("x") as f:
        json.dump(
            {
                "eligible": len(cases),
                "n": len(view),
                "arms": table,
                "reference_arm": a.reference_arm,
                "reference_minus_arm": comparisons,
                "cases": cases,
                **({"damage_strata": stratified} if a.damage_strata else {}),
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
