"""Reuse the original 8B evaluator on frozen drawings and projected transferred requests."""

import argparse
from pathlib import Path

import numpy as np
from bound_paired_assignments import DRAW, LOOK
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_stitch_addresses import HITS, KEYS, STATUS, assess
from paired_controls import references
from predict_stitch_program import digest, record_json
from score_joint_runs import effect
from score_stitch_program import reference
from seam_fragments import signature
from select_by_draft import ARMS, predictions
from summarize_visual_mates import interval

# The fixed evaluator accepts two unrestricted request slots in addition to
# mandatory equality and (where available) the unmodified native emission.
# Slot names do not specify the new methods. Never attribute address-table
# coverage statistics to them. Keep the native controls as replay checks.
SLOTS = {"length": "reader", "procedure": "mixed"}
EVAL = tuple(k for k in KEYS if k not in HITS)
DELTAS = ("t2", "strict", "verified", "joint", "full_rule", "own", "iou_ppm", "f1_ppm")


def resolve(item, key):
    v = item["variants"][key]
    return item["variants"][v["owner"]] if "owner" in v else v


def assess_once(text, arm, raw, projected, truth, old, scores, pilot):
    controls = ["equal"] + (["emitted"] if arm == "program" else [])
    if "invalid" in raw:
        if raw != projected:
            raise ValueError("Rejection drift")
        feed = raw
    else:
        v = {k: resolve(raw, k) for k in controls}
        if resolve(raw, "procedure") != projected["variants"]["procedure"]:
            raise ValueError("Table control drift")
        for key, m in SLOTS.items():
            v[key] = projected["variants"][m]
        feed = {"variants": v, "coverage": raw["coverage"]}
    if pilot:
        replay, _ = assess(text, arm, raw, truth)
        if any(row != old["results"][arm + "_" + k] for k, row in replay.items()):
            raise ValueError("Baseline drift")
    now, proof = assess(text, arm, feed, truth)
    if proof.get("initial") != old["proof"][arm].get("initial"):
        raise ValueError("Map drift")
    for k in controls:
        if now[k] != old["results"][arm + "_" + k]:
            raise ValueError("Native control drift")
    out = {}
    for k, row in [*now.items(), ("table", old["results"][arm + "_procedure"])]:
        name = "procedure" if k == "table" else SLOTS.get(k, k)
        key = arm + "_" + name
        if (
            name in ("reader", "mixed", "procedure")
            and not row["solver_failed"]
            and any(
                row[f] != scores[key][f]
                for f in ("complete", "full_rule", "correct", "ease", "gather", "other")
            )
        ):
            raise ValueError("Transferred requests changed")
        if sum(row[q] for q in STATUS) != 1:
            raise ValueError("Missing status")
        out[key] = {field: row[field] for field in EVAL}
    return out, proof


def tables(rows):
    scores = []
    pairs = []
    for k in rows[0]:
        total = {f: sum(r[k][f] for r in rows) for f in EVAL}
        for f in ("iou_ppm", "f1_ppm"):
            total[f] = round(total[f] / len(rows))
        scores.append(dict(support="all", method=k, n=len(rows), **total))
    for arm in ARMS:
        left = arm + "_mixed"
        for ctrl in ("reader", "procedure", "equal", "emitted"):
            right = arm + "_" + ctrl
            if right not in rows[0]:
                continue
            delta = np.array(
                [
                    [
                        (r[left][k] - r[right][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in DELTAS
                    ]
                    for r in rows
                ]
            )
            for f, c, ci in zip(DELTAS, delta.T, interval(delta), strict=True):
                pairs.append(effect("all", left, right, f, c, ci))
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(validation, refs, draw, lookup, head, first):
    part = "first" if first else "all"
    out = head / "execution"
    if (
        not out.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
        or digest(draw / "all/done.json") != DRAW
        or digest(lookup / "all/done.json") != LOOK
    ):
        raise ValueError("Only sealed development runs")
    _, df = inputs(draw, "all", "project_stitch_addresses")
    lm, lf = inputs(lookup, "all", "grade_stitch_addresses")
    pm, pf = inputs(head / "project", "all", "solve_draft_amounts")
    gm, gf = inputs(head / "mix_grade", "all", "grade_draft_amounts")
    if (
        lm["refs"] != digest(refs)
        or gm["lookup"] != LOOK
        or pm["draw"] != DRAW
        or pm["mix"] != gm["mix"]
        or lm["metrics"] != digest(Path("sewable/eval/metrics.py"))
        or lm["transfer"] != digest(Path("sewable/eval/sewability.py"))
    ):
        raise ValueError("Inconsistent checks")
    data, text = predictions(validation)
    cases = data["cases"][112 : 120 if first else 500]
    truth = references(cases, "val", refs)
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "project": digest(head / "project/all/done.json"),
            "grade": digest(head / "mix_grade/all/done.json"),
            "lookup": LOOK,
            "draw": DRAW,
            "slots": SLOTS,
            "helpers": signature(
                (
                    "solve_draft_amounts",
                    "grade_draft_amounts",
                    "grade_stitch_addresses",
                    "score_stitch_program",
                    "paired_controls",
                    "select_by_draft",
                    "rematch_coupled_images",
                    "score_rule_recovery",
                    "score_joint_runs",
                    "summarize_visual_mates",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "check_draft_execution")[1]
    files = {}
    rows = []
    for c in cases:
        i = c["rank"]
        name = f"case_{i:03d}.json"
        d = checked(draw, df, i)
        old = checked(lookup, lf, i)
        p = checked(head / "project", pf, i)
        g = checked(head / "mix_grade", gf, i)
        if (
            old["input"] != df[name]
            or d["design"] != c["design_id"]
            or p["input"] != g["input"]
        ):
            raise ValueError("Unpaired results")
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["input"] != pf[name] or row["grade"] != gf[name]:
                raise ValueError("Changed pilot")
        else:
            target = reference(truth[c["garment_id"]])
            results = {}
            proof = {}
            for a in ARMS:
                r, proof[a] = assess_once(
                    text[a][i - 1],
                    a,
                    d["drawings"][a],
                    p["drawings"][a],
                    target,
                    old,
                    g["results"],
                    first,
                )
                results.update(r)
            row = {
                "rank": i,
                "source": h,
                "input": pf[name],
                "grade": gf[name],
                "results": results,
                "proof": proof,
            }
            record_json(out / name, row)
        files[name] = digest(out / name)
        rows.append(row["results"])
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "refs", "draw", "lookup", "head"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
