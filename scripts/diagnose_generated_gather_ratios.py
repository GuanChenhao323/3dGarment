"""Replace only ratios of correctly directed predicted gathers, for diagnosis only."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from repair_rectangular_panels import residual
from score_stitch_program import checked, matched_ops, reference
from solve_local_seam_graph import solve_local
from trace_sparse_repairs import seam_checks

from sewable.eval.metrics import panel_iou_cd
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.schema import text_to_pattern
from sewable.gen.stitch_program import compact


def key(op):
    return pair(*op[1:3])


def replace(predicted, declared):
    truth = {key(s): s for s in declared if s[0] == "gather"}
    eligible = set()
    changed = set()
    ops = []
    for pred in predicted:
        k = key(pred)
        gt = truth.get(k)
        if gt is not None and pred[0] == "gather" and tuple(gt[1]) == tuple(pred[1]):
            eligible.add(k)
            if pred[3] != gt[3]:
                changed.add(k)
            pred = [*pred[:3], gt[3]]
        ops.append(pred)
    return ops, eligible, changed


def previous(trace, name):
    checks = seam_checks(trace["arms"][name]["report"]["items"])
    return {k for k, v in checks.items() if v["status"] in ("pass", "warn")}, set(
        checks
    )


def assess(item, ref, trace, baseline):
    p = text_to_pattern(item["raw"])[0]
    gt, truth = reference(ref)
    grade, info = intent_transfer(p, gt, truth, matching=panel_iou_cd(p, gt))
    if json.loads(compact(info["per_stitch"])) != trace["source_map"]:
        raise ValueError("Reference map changed")
    oracle = matched_ops(grade)
    if json.loads(compact(oracle)) != trace["arms"]["declared_matched"]["operations"]:
        raise ValueError("Reference operations changed")
    pred = trace["arms"]["predicted"]["operations"]
    new, eligible, changed = replace(pred, oracle)
    out = solve_local(p, new)
    motion = max(
        float(np.abs(panel.vertices - p.panels[k].vertices).sum(axis=1).max())
        for k, panel in out.panels.items()
    )
    if not motion <= 10.00001:
        raise ValueError("Budget violation")
    report, after, seen = checked(out, grade)
    raw, seen_raw = previous(trace, "raw")
    predicted, seen_pred = previous(trace, "predicted")
    declared, seen_decl = previous(trace, "declared_matched")
    common = seen & seen_raw & seen_pred & seen_decl
    matched = {key(op) for op in oracle} & common
    gathers = {key(op) for op in oracle if op[0] == "gather"} & common
    repaired = (after - raw) & matched
    harmed = (raw - after) & matched
    repaired_by_oracle_only = (declared - raw - predicted) & gathers
    directed = repaired_by_oracle_only & eligible
    already_ok = {
        key(op) for op in pred if key(op) in directed and residual(p, op) <= 3
    }
    native = int(
        bool(matched) and len(seen) == len(p.stitches) and t2_from_report(report)
    )
    geom = panel_iou_cd(out, gt)
    row = {
        "rank": item["rank"],
        "n_gather": len(gathers),
        "eligible": len(eligible & common),
        "changed": len(changed & common),
        "unscored": len(oracle) - len(matched),
        "missing_repairs": len(repaired_by_oracle_only),
        "correct_direction": len(directed),
        "pred_within_tolerance": len(already_ok),
        "recovered_direct": len(directed & after),
        "recovered_indirect": len((repaired_by_oracle_only - eligible) & after),
        "repair": len(repaired),
        "harm": len(harmed),
        "gather_repair": len(repaired & gathers),
        "gather_harm": len(harmed & gathers),
        "lost_vs_prediction": len((predicted - after) & matched),
        "gained_vs_prediction": len((after - predicted) & matched),
        "t2": native,
        "before_t2": int(baseline["t2"]),
        "strict": native * int(baseline["complete"]),
        "before_strict": int(baseline["strict"]),
        "cd_mm": geom["cd_mm_mean"],
        "before_cd_mm": float(baseline["cd_mm"]),
        "iou": geom["iou_mean"],
        "before_iou": float(baseline["iou"]),
        "max_l1_mm": motion,
    }
    if not changed and (
        row["lost_vs_prediction"]
        or row["gained_vs_prediction"]
        or abs(row["cd_mm"] - row["before_cd_mm"]) > 1e-7
    ):
        raise ValueError("Negative control failed")
    return row, {
        "operations": new,
        "report": report,
        "pattern": out.to_json(),
        "directed": sorted(directed),
        "changed": sorted(changed),
    }


def run(source, scores, refs, out):
    protocol = read(scores / "protocol.json")
    if (
        digest(source / "protocol.json") != protocol["predictor"]
        or digest(refs) != protocol["reference"]
        or digest(Path(__file__).with_name("solve_local_seam_graph.py"))
        != protocol["solver"]
    ):
        raise ValueError("Different study inputs or solver")
    ranks = read(source / "protocol.json")["ranks"]
    with (scores / "scores.csv").open() as f:
        baseline = {
            int(x["rank"]): x for x in csv.DictReader(f) if x["arm"] == "predicted"
        }
    if sorted(baseline) != ranks:
        raise ValueError("Unpaired enrollment")
    valid = {i for i, x in baseline.items() if x["status"] in ("ok", "no_match")}
    items = {}
    for i, sha in zip(ranks, protocol["cases"], strict=True):
        path = source / f"case_{i:03d}.json"
        if digest(path) != sha:
            raise ValueError("Changed generation")
        if i in valid:
            items[i] = read(path)
    needed = {x["garment_id"] for x in items.values()}
    with refs.open() as f:
        truth = {
            r["garment_id"]: r for r in map(json.loads, f) if r["garment_id"] in needed
        }
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "scores": digest(scores / "scores.csv"),
            "protocol": digest(scores / "protocol.json"),
            "n": len(ranks),
            "status": dict(Counter(r["status"] for r in baseline.values())),
        },
    )
    rows = []
    for i, x in items.items():
        trace = read(scores / f"trace_{i:03d}.json")
        if x["id"] != trace["id"]:
            raise ValueError("Mismatched generation")
        row, detail = assess(x, truth[x["garment_id"]], trace, baseline[i])
        record_json(out / f"trace_{i:03d}.json", json.loads(compact(detail)))
        rows.append(row)
    if not rows:
        raise ValueError("No gradable pairs")
    with (out / "diagnostic.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "n": len(ranks),
        "graded": len(rows),
        "changed_designs": sum(r["changed"] > 0 for r in rows),
    }
    for k in rows[0]:
        if k == "rank":
            continue
        vals = [r[k] for r in rows]
        if k == "max_l1_mm":
            summary[k] = max(vals)
        elif k.endswith(("cd_mm", "iou")):
            summary[k] = sum(vals) / len(vals)
        else:
            summary[k] = sum(vals)
    record_json(out / "summary.json", summary)
    print(compact(summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "scores", "refs", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    run(a.source, a.scores, a.refs, a.out)
