"""Exploratory calibration only. The origin and rules are exact validation targets."""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from refine_directed_ease import refine
from score_stitch_program import checked, parse_output, reference
from seam_fragments import signature
from solve_local_seam_graph import residual, solve_local
from trace_sparse_repairs import seam_checks

from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of


def evaluate(study, refs, replay, out, n):
    source = study / "paired/program.val.jsonl"
    protocol = read(replay / "protocol.json")
    if (
        digest(source) != protocol["source"]
        or digest(refs) != protocol["refs"]
        or not out.resolve().is_relative_to(Path.home().resolve())
        or protocol["helpers"] != signature(protocol["helpers"])
    ):
        raise ValueError("Different validation replay")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "source": digest(replay / "protocol.json"),
            "helpers": signature(
                [
                    "grade_target_ease",
                    "refine_directed_ease",
                    "guard_cut_geometry",
                    "solve_local_seam_graph",
                ]
            ),
        },
    )
    with source.open() as f:
        cases = list(map(json.loads, f))[:n]
    wanted = {x["garment_id"] for x in cases}
    with refs.open() as f:
        ref = {
            r["garment_id"]: r for r in map(json.loads, f) if r["garment_id"] in wanted
        }
    if len(cases) != n or len(ref) != n:
        raise ValueError("Incomplete validation")
    for i, c in enumerate(cases, 1):
        prev = read(replay / f"target_{i:04d}.json")
        row = next(r for r in prev["scores"] if r["method"] == "predicted")
        trace = prev["trace"]["arms"]["predicted"]
        if (
            prev["rank"] != i
            or prev["design"] != c["design_id"]
            or c["split"] != "val"
            or ref[c["garment_id"]]["design_id"] != c["design_id"]
            or row["status"] != "ok"
        ):
            raise ValueError("Mismatched target")
        path = out / f"ease_{i:04d}.json"
        if not path.exists():
            rec = compare(c, ref[c["garment_id"]], row, trace)
            record_json(
                path, json.loads(compact({"rank": i, "design": c["design_id"], **rec}))
            )
        rec = read(path)
        if rec["rank"] != i or rec["design"] != c["design_id"]:
            raise ValueError("Wrong rank")
        yield rec["stats"]


def compare(c, ref, row, trace):
    stats = Counter(
        n=1,
        t2=row["t2"],
        t2_after=row["t2"],
        t1=row["t1_fail"],
        t1_after=row["t1_fail"],
        iou=row["iou"],
        iou_after=row["iou"],
        f1=row["f1"],
        f1_after=row["f1"],
    )

    def count_bad(report):
        return sum(
            t["status"] == "fail" and t["check"] == "ease_ratio"
            for t in report["items"]
        )

    stats["bad"] = stats["bad_after"] = count_bad(trace["report"])
    if not any(op[0] == "ease" for op in trace["operations"]):
        return {"stats": stats}
    origin, ops, _ = parse_output(target_of(c), "program")
    p = solve_local(origin, ops)
    if json.loads(compact(p.to_json())) != trace["pattern"]:
        raise ValueError("Solver changed")
    from compare_visible_repairs import pair

    by_pair = {pair(*op[1:3]): op for op in ops}
    for key, item in seam_checks(trace["report"]["items"]).items():
        if item["check"] != "ease_ratio":
            continue
        op = by_pair[key]
        if op[0] != "ease":
            raise ValueError("Unknown instruction")
        gap = float(residual(p, op))
        stats["ease"] += 1
        stats["over_one"] += gap > 1
        stats["bad_within_three"] += item["status"] == "fail" and gap <= 3
    q = refine(origin, p, ops)
    if q is p:
        return {"stats": stats}
    gt, truth = reference(ref)
    grade, _ = intent_transfer(origin, gt, truth, matching=panel_iou_cd(origin, gt))
    _, before, keys = checked(p, grade)
    report, after, new_keys = checked(q, grade)
    if keys != new_keys or not keys or len(keys) != row["n_gt"] or not row["complete"]:
        raise ValueError("Different map")
    motion = max(
        np.abs(panel.vertices - origin.panels[k].vertices).sum(1).max()
        for k, panel in q.panels.items()
    )
    if motion > 10.00001:
        raise ValueError("Movement exceeded")
    match = panel_iou_cd(q, gt)
    stats["iou_after"] = match["iou_mean"]
    stats["f1_after"] = stitch_f1(q, gt, matching=match)["f1"]
    stats["t2_after"] = int(t2_from_report(report))
    stats["gain"] = int(stats["t2_after"] > row["t2"])
    stats["loss"] = int(stats["t2_after"] < row["t2"])
    stats["t1_after"] = int(report["summary"]["T1"]["status"] == "fail")
    stats["bad_after"] = count_bad(report)
    stats.update(changed=1, fixed=len(after - before), harm=len(before - after))
    return {
        "stats": stats,
        "pattern": q.to_json(),
        "report": report,
        "max_l1_mm": float(motion),
    }


def summarize(records, n):
    c = Counter()
    for r in records:
        c.update(r)
    if c["n"] != n:
        raise ValueError("Missing target")
    out = {
        k: int(c[k])
        for k in [
            "n",
            "ease",
            "over_one",
            "bad",
            "bad_within_three",
            "bad_after",
            "changed",
            "fixed",
            "harm",
            "t2",
            "t2_after",
            "gain",
            "loss",
            "t1",
            "t1_after",
        ]
    }
    for k in ("iou", "iou_after", "f1", "f1_after"):
        out[k + "_ppm"] = round(c[k] * 1e6 / n)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("study", "refs", "replay", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--n", type=int, choices=[8, 500], required=True)
    args = ap.parse_args()
    row = summarize(evaluate(**vars(args)), args.n)
    w = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
    w.writeheader()
    w.writerow(row)
