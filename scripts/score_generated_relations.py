"""Score frozen image generations with one independent seam map per design."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_repair_geometry import samples
from solve_local_seam_graph import solve_local
from trace_sparse_repairs import seam_checks

from sewable.check import check_pattern
from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer, schema_rejection, t2_from_report
from sewable.gen.schema import geometry_text, schema_violations, text_to_pattern

ARMS = ("raw", "equal", "predicted", "declared_matched")


def operations(graph, matched=False):
    ops = []
    for c in graph.constraints:
        if matched and c.meta.get("source") != "gt_match":
            continue
        if c.type not in ("seam_equal", "ease", "gather"):
            continue
        op = [c.type, c.args["a"], c.args["b"]]
        if c.type != "seam_equal":
            op.append(c.args["r" if c.type == "gather" else "r_max"])
        ops.append(op)
    return sorted(ops, key=lambda op: pair(*op[1:3]))


def seam_keys(p):
    return sorted(pair(s.a, s.b) for s in p.stitches)


def checked(p, graph):
    report = check_pattern(p, graph).to_json()
    items = seam_checks(report["items"])
    good = {k for k, v in items.items() if v["status"] in ("pass", "warn")}
    return report, good, set(items)


def assess(item, ref):
    rows = {
        arm: {
            "rank": item["rank"],
            "arm": arm,
            "status": "pending",
            "n_pred": 0,
            "n_gt": 0,
            "matched": 0,
            "unmatched": 0,
            "complete": 0,
            "t2": 0,
            "strict": 0,
            "iou": 0,
            "f1": 0,
            "cd_mm": None,
            "prompt_delta_mm": None,
            "moved": 0,
            "max_l1_mm": None,
            "repair": None,
            "harm": None,
            "gather_repair": None,
            "gather_harm": None,
            "checked": None,
        }
        for arm in ARMS
    }
    trace = {"id": item["id"], "arms": {}}
    raw = text_to_pattern(item["raw"])[0]
    if raw.meta["rejected"] or ref is None:
        for r in rows.values():
            r["status"] = (
                "generation_rejected" if raw.meta["rejected"] else "missing_reference"
            )
        return rows, trace
    if item["garment_id"] != ref["garment_id"] or ref["split"] != "test":
        raise ValueError("Incorrect reference")
    gtext = item["geometry_text"]
    if gtext != geometry_text(raw, include_placement=True, stitch_lengths=True):
        raise ValueError("Stale prompt")
    prompt = text_to_pattern("{}", geometry_text=gtext)[0]
    keys = seam_keys(raw)
    delta = float(np.linalg.norm(samples(raw) - samples(prompt), axis=1).max())
    if (
        keys != seam_keys(prompt)
        or set(raw.panels) != set(prompt.panels)
        or not delta <= 0.051
        or len(keys) != len(set(keys))
    ):
        raise ValueError("Geometry or stitch identity changed")
    # The rounded geometry is for the predictor alone. Execute on original coordinates.
    parsed, proposed, issues = text_to_pattern(item["response"], geometry_text=gtext)
    errors = schema_violations(issues) + schema_rejection(parsed, proposed)
    pred = operations(proposed)
    if parsed.meta["rejected"] or [pair(*op[1:3]) for op in pred] != keys:
        errors.append("Rejected or incomplete relations")
    trace["prediction_errors"] = errors
    gt, truth, _ = text_to_pattern(
        ref["messages"][-1]["content"][0]["text"],
        geometry_text=ref["geometry_text"],
        provenance="harvested",
    )
    if gt.meta["rejected"] or schema_rejection(gt, truth):
        raise ValueError("Invalid frozen reference")
    alignment = panel_iou_cd(raw, gt)
    counts = stitch_f1(raw, gt, matching=alignment)
    grade, info = intent_transfer(raw, gt, truth, matching=alignment)
    oracle = operations(grade, matched=True)
    matched = {pair(*op[1:3]) for op in oracle}
    gathers = {pair(*op[1:3]) for op in oracle if op[0] == "gather"}
    if (
        info["n_declared"]
        or len(matched) != info["n_gt_match"]
        or len(matched) > counts["tp"]
    ):
        raise ValueError("Inconsistent matched declarations")
    complete = int(len(matched) == len(keys) == len(gt.stitches) > 0)
    trace["source_map"] = info["per_stitch"]
    base, before, checked_before = checked(raw, grade)
    arms = {
        "raw": [],
        "equal": [["seam_equal", *k] for k in keys],
        "predicted": pred,
        "declared_matched": oracle,
    }
    for arm, ops in arms.items():
        row = rows[arm]
        row.update(
            n_pred=len(keys),
            n_gt=len(gt.stitches),
            matched=len(matched),
            unmatched=info["n_unmatched"],
            complete=complete,
            prompt_delta_mm=delta,
        )
        if arm == "predicted" and errors:
            row["status"] = "schema_rejected"
            continue
        out = solve_local(raw, ops) if ops else raw
        motion = max(
            float(np.abs(p.vertices - raw.panels[n].vertices).sum(axis=1).max())
            for n, p in out.panels.items()
        )
        if motion > 10.00001 or seam_keys(out) != keys:
            raise ValueError("Repair changed topology or exceeded budget")
        report, after, checked_after = (
            checked(out, grade) if out is not raw else (base, before, checked_before)
        )
        geom = panel_iou_cd(out, gt) if out is not raw else alignment
        scored = checked_before & checked_after & matched
        fixed = (after - before) & scored
        harmed = (before - after) & scored
        success = int(
            bool(matched) and len(checked_after) == len(keys) and t2_from_report(report)
        )
        row.update(
            status="ok" if matched else "no_match",
            t2=success,
            strict=success * complete,
            iou=geom["iou_mean"],
            cd_mm=geom["cd_mm_mean"],
            f1=stitch_f1(out, gt, matching=geom)["f1"],
            moved=int(motion > 1e-7),
            max_l1_mm=motion,
            repair=len(fixed),
            harm=len(harmed),
            gather_repair=len(fixed & gathers),
            gather_harm=len(harmed & gathers),
            checked=len(scored),
        )
        trace["arms"][arm] = {
            "pattern": out.to_json(),
            "operations": ops,
            "report": report,
            "fixed": sorted(fixed),
            "harmed": sorted(harmed),
        }
    return rows, trace


def run(a):
    protocol = a.input / "protocol.json"
    ranks = json.loads(protocol.read_text())["ranks"]
    items = [json.loads((a.input / f"case_{i:03d}.json").read_text()) for i in ranks]
    ids = {x["garment_id"] for x in items}
    if len(ids) != len(ranks) or [x["rank"] for x in items] != ranks:
        raise ValueError("Unpaired inputs")
    refs = {}
    with a.reference.open() as f:
        for line in f:
            ref = json.loads(line)
            k = ref["garment_id"]
            if k in ids:
                if k in refs:
                    raise ValueError("Ambiguous reference")
                refs[k] = ref
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "predictor": digest(protocol),
            "reference": digest(a.reference),
            "code": digest(Path(__file__)),
            "solver": digest(Path(__file__).with_name("solve_local_seam_graph.py")),
            "cases": [digest(a.input / f"case_{i:03d}.json") for i in ranks],
        },
    )
    all_rows = []
    for x in items:
        i = x["rank"]
        rows, trace = assess(x, refs.get(x["garment_id"]))
        record_json(
            a.out / f"trace_{i:03d}.json",
            json.loads(json.dumps(trace, allow_nan=False)),
        )
        all_rows.extend(rows.values())
        print(
            i,
            rows["predicted"]["status"],
            rows["raw"]["matched"],
            rows["raw"]["n_gt"],
            flush=True,
        )
    with (a.out / "scores.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("input", "reference", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
