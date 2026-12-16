"""Grade sealed path-limited projections against the original per-design one-step outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np
from bound_paired_assignments import DRAW, LOOK
from check_draft_execution import DELTAS, EVAL
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_addresses import STATUS, assess
from paired_controls import references
from predict_stitch_program import digest, record_json
from reproject_free_drawings import NAMES, source_item
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from select_by_draft import ARMS, predictions
from summarize_visual_mates import interval

from sewable.gen.stitch_program import compact


def totals(rows):
    scores = []
    pairs = []
    for key in rows[0]:
        if key.startswith("base_"):
            continue
        control = "base_" + key
        summary = {k: sum(r[key][k] for r in rows) for k in EVAL}
        for k in ("iou_ppm", "f1_ppm"):
            summary[k] = round(summary[k] / len(rows))
        scores.append(dict(support="all", method=key, n=len(rows), **summary))
        delta = np.array(
            [
                [
                    (r[key][k] - r[control][k]) / (1e6 if k.endswith("_ppm") else 1)
                    for k in DELTAS
                ]
                for r in rows
            ]
        )
        for k, d, ci in zip(DELTAS, delta.T, interval(delta), strict=True):
            pairs.append(effect("all", key, control, k, d, ci))
    return {"scores.csv": scores, "pairs.csv": pairs}


def compare(text, arm, before, after, old, truth, pilot):
    if before.get("invalid") != after.get("invalid") or before.get(
        "coverage"
    ) != after.get("coverage"):
        raise ValueError("Invalid comparison")
    for k, v in before.get("variants", {}).items():
        if after["variants"][k].get("operations") != v.get("operations"):
            raise ValueError("Changed requests")
    if pilot:
        baseline, _ = assess(text, arm, before, truth)
        for k, r in baseline.items():
            if {f: r[f] for f in EVAL} != old["results"][arm + "_" + NAMES[k]]:
                raise ValueError("Pilot replay failed")
    current, proof = assess(text, arm, after, truth)
    if proof.get("initial") != old["proof"][arm].get("initial"):
        raise ValueError("Changed initial assignment")
    rows = {}
    for k, r in current.items():
        key = arm + "_" + NAMES[k]
        b = old["results"][key]
        if (
            sum(r[f] for f in STATUS) != 1
            or r["generation_rejected"] != b["generation_rejected"]
        ):
            raise ValueError("Denominator drift")
        if (
            not r["solver_failed"]
            and not b["solver_failed"]
            and any(
                r[f] != b[f]
                for f in (
                    "correct",
                    "n_gt",
                    "n_pred",
                    "matched",
                    "complete",
                    "full_rule",
                    "kind",
                    "side",
                )
            )
        ):
            raise ValueError("Instruction drift")
        rows[key] = {f: r[f] for f in EVAL}
        rows["base_" + key] = b
    return rows, proof


def run(validation, refs, draw, lookup, head, first):
    out = head / "refined_scores"
    if not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve()):
        raise ValueError("Home only")
    if (
        digest(draw / "all/done.json") != DRAW
        or digest(lookup / "all/done.json") != LOOK
    ):
        raise ValueError("Study changed")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    lm, _ = inputs(lookup, "all", "grade_stitch_addresses")
    _, pf = inputs(head / "project", "all", "solve_draft_amounts")
    em, ef = inputs(head / "execution", "all", "check_draft_execution")
    rm, rf = inputs(head / "refined", "all", "reproject_free_drawings")
    if (
        rm["project"] != digest(head / "project/all/done.json")
        or em["project"] != rm["project"]
        or em["lookup"] != LOOK
        or rm["draw"] != DRAW
        or em["draw"] != DRAW
        or lm["refs"] != digest(refs)
        or rm["slots"] != NAMES
        or any(
            digest(Path("sewable", k + ".py")) != v for k, v in rm["modules"].items()
        )
    ):
        raise ValueError("Controls changed")
    data, text = predictions(validation)
    cases = data["cases"][112 : 120 if first else 500]
    truth = references(cases, "val", refs)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "projections": digest(head / "refined/all/done.json"),
            "baseline": digest(head / "execution/all/done.json"),
            "refs": lm["refs"],
            "helpers": signature(
                (
                    "check_draft_execution",
                    "grade_stitch_addresses",
                    "reproject_free_drawings",
                    "score_stitch_program",
                    "select_by_draft",
                    "paired_controls",
                    "summarize_visual_mates",
                    "score_joint_runs",
                    "rematch_coupled_images",
                    "score_rule_recovery",
                )
            ),
            "modules": {
                k: digest(Path("sewable", k + ".py"))
                for k in ("eval/metrics", "eval/sewability")
            },
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_free_refinement")[1]
    files = {}
    results = []
    for c in cases:
        i = c["rank"]
        name = f"case_{i:03d}.json"
        d = checked(draw, df, i)
        proj = checked(head / "project", pf, i)
        old = checked(head / "execution", ef, i)
        result = checked(head / "refined", rf, i)
        if (
            d["design"] != c["design_id"]
            or old["input"] != pf[name]
            or result["input"] != pf[name]
            or result["raw"] != df[name]
        ):
            raise ValueError("Different drawing")
        row = {
            "source": h,
            "rank": i,
            "input": rf[name],
            "baseline": ef[name],
            "results": {},
            "proof": {},
        }
        target = reference(truth[c["garment_id"]])
        for arm in ARMS:
            before = source_item(d["drawings"][arm], proj["drawings"][arm])
            values, row["proof"][arm] = compare(
                text[arm][i - 1],
                arm,
                before,
                result["drawings"][arm],
                old,
                target,
                first,
            )
            row["results"].update(values)
        # JSON serializes the audit's tuple-valued edge references as lists.
        if pilot and i <= 120 and compact(checked(out, pilot, i)) != compact(row):
            raise ValueError("Pilot drift")
        record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        results.append(row["results"])
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files, totals(results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "draw", "lookup", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
