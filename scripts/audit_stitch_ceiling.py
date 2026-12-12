"""Which unseen archived targets can still satisfy the joint endpoint with coordinates alone?"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from audit_stitch_novelty import ARCHIVE, ordered, records
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from repair_rectangular_panels import residual
from score_stitch_program import checked, matched_ops, reference
from solve_local_seam_graph import solve_local

from sewable.eval.metrics import panel_iou_cd
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.schema import text_to_pattern


def run(root, inventory, out, scores=None):
    protocol = read(inventory / "protocol.json")
    src = root / "pilot4b/geomonly/raw.jsonl"
    refs = root / "sft/freeze_v2_len/sft.test.jsonl"
    if (
        protocol["pilot"]
        or digest(src) != ARCHIVE
        or digest(refs) != protocol["reference"]
        or digest(inventory / "archive.csv")
        != digest(Path("reports/generated_novelty_453.csv"))
    ):
        raise ValueError("Unexpected inventory")
    cohort = list(ordered(inventory / "archive.csv"))
    if len(cohort) != 453:
        raise ValueError("Incomplete archive")
    eligible = [r for r in cohort if r["same_exact"] == r["complete"] == "1"]
    ranks = {int(r["rank"]) for r in eligible if r["exact"] == "0"}
    raw = {i: x for i, x in enumerate(records(src), 1) if i in ranks}
    wanted = {x["garment_id"] for x in raw.values()}
    truth = {r["garment_id"]: r for r in records(refs) if r["garment_id"] in wanted}
    result = {
        "joint_ceiling": dict(
            Counter("seen" if r["exact"] == "1" else "unseen" for r in eligible)
        ),
        "cases": [],
    }
    for i, x in raw.items():
        gt, graph = reference(truth[x["garment_id"]])
        p = text_to_pattern(x["text"])[0]
        grade, _ = intent_transfer(p, gt, graph, matching=panel_iou_cd(p, gt))
        ops = matched_ops(grade)
        if len(ops) != len(gt.stitches) or len(ops) != len(p.stitches):
            raise ValueError("Changed match")
        plans = {
            "raw": [],
            "equal": [["seam_equal", *pair(*q[1:3])] for q in ops],
            "declared_matched": ops,
        }
        if scores:
            trace = read(scores / f"trace_{i:03d}.json")
            if trace["id"] != x["id"]:
                raise ValueError("Wrong generation")
            if "predicted" in trace["arms"]:
                plans["predicted"] = trace["arms"]["predicted"]["operations"]
        stats = {}
        for name, plan in plans.items():
            y = solve_local(p, plan) if plan else p
            report, valid, keys = checked(y, grade)
            err = [float(residual(y, q)) for q in ops]
            geom = panel_iou_cd(y, gt)
            stats[name] = {
                "t2": int(len(keys) == len(ops) and t2_from_report(report)),
                "checked": len(keys),
                "valid": len(valid),
                "max_directed_mm": max(err),
                "iou": geom["iou_mean"],
                "cd_mm": geom["cd_mm_mean"],
                "motion": max(
                    float(np.abs(v.vertices - p.panels[k].vertices).sum(axis=1).max())
                    for k, v in y.panels.items()
                ),
            }
            if stats[name]["motion"] > 10.00001:
                raise ValueError("Exceeded movement budget")
        if scores:
            with (scores / "scores.csv").open() as f:
                rows = {r["arm"]: r for r in csv.DictReader(f) if int(r["rank"]) == i}
            if set(rows) != set(plans) | {"predicted"}:
                raise ValueError("Missing comparison")
            for name, values in stats.items():
                row = rows[name]
                if (
                    row["complete"] != "1"
                    or values["t2"] != int(row["t2"])
                    or abs(values["iou"] - float(row["iou"])) > 1e-7
                ):
                    raise ValueError("Mismatch with scored trace")
            if "predicted" not in plans:
                if rows["predicted"]["status"] != "schema_rejected":
                    raise ValueError("Missing program")
                stats["predicted"] = {"t2": 0, "status": "schema_rejected"}
        result["cases"].append(
            {"rank": i, "declarations": dict(Counter(q[0] for q in ops)), "arms": stats}
        )
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "inventory": digest(inventory / "archive.csv"),
            "code": digest(Path(__file__)),
            "solver": digest(Path(__file__).with_name("solve_local_seam_graph.py")),
            "scores": digest(scores / "scores.csv") if scores else None,
        },
    )
    record_json(out / "result.json", result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "inventory", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--scores", type=Path)
    run(**vars(parser.parse_args()))
