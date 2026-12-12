"""Replay four neural rule estimators on the same original E0 generations and fixed matches."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from audit_seam_reach import ARCHIVE, PILOT, inputs, write
from compare_visible_repairs import pair
from infer_visual_archive import MODELS
from predict_stitch_program import digest, read, record_json
from score_stitch_program import checked
from solve_local_seam_graph import residual, solve_local

from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import t2_from_report
from sewable.gen.stitch_program import compact

ALL = ("raw", "equal", *MODELS, "declared")


def blank(rank, method, status):
    return {
        "rank": rank,
        "method": method,
        "status": status,
        **dict.fromkeys(
            (
                "t2",
                "complete",
                "strict",
                "directed",
                "exact_directed",
                "matched",
                "correct",
                "gather",
                "gather_correct",
                "over",
                "fixed",
                "harmed",
                "moved",
                "solver_failed",
            ),
            0,
        ),
        "motion": None,
        "iou": 0.0,
        "f1": 0.0,
        "cd_mm": None,
    }


def validate(p, pred):
    expected = sorted(pair(s.a, s.b) for s in p.stitches)
    if pred["self"] != sum(s.a[0] == s.b[0] for s in p.stitches) or len(
        expected
    ) != len(set(expected)):
        raise ValueError("Invalid stitch inventory")
    for m in MODELS:
        if [pair(*op[1:3]) for op in pred[m]] != expected:
            raise ValueError("Rule changed the generated sewing plan")
        for op in pred[m]:
            k = op[0]
            if k not in ("seam_equal", "ease", "gather") or len(op) != (
                3 if k == "seam_equal" else 4
            ):
                raise ValueError("Unrecognized rule")
            if (
                k == "ease"
                and not 0 <= op[3] <= 0.5
                or k == "gather"
                and not 1.1 <= op[3] < math.inf
            ):
                raise ValueError("Invalid parameter")
            if op[1][0] == op[2][0] and k != "seam_equal":
                raise ValueError("Within-panel fallback changed")
    return expected


def rule_hits(ops, truth):
    by = {pair(*op[1:3]): op for op in ops}
    right = 0
    gather = 0
    for op in truth:
        h = by.get(pair(*op[1:3]))
        if (
            h
            and h[0] == op[0]
            and (op[0] == "seam_equal" or tuple(h[1]) == tuple(op[1]))
        ):
            right += 1
            gather += int(op[0] == "gather")
    return right, gather


def evaluate(i, status, case, pred, base, topology):
    rows = {m: blank(i, m, status) for m in ALL}
    trace = {}
    if pred["rank"] != i or base["status"] != status or topology["status"] != status:
        raise ValueError("Enrollment mismatch")
    if case is None:
        return list(rows.values()), trace
    p, gt, geom, grade, truth = case
    keys = validate(p, pred)
    complete = int(len(keys) == len(gt.stitches) == len(truth) > 0)
    if int(base["complete"]) != complete or int(base["matched"]) != len(truth):
        raise ValueError("Reference match changed")
    bad0 = {j for j, op in enumerate(truth) if residual(p, op) > 3}
    if len(bad0) != int(base["over"]):
        raise ValueError("Changed directed metric")
    plans = {
        "raw": [],
        "equal": [["seam_equal", *k] for k in keys],
        **{m: pred[m] for m in MODELS},
        "declared": truth,
    }
    cache = {}
    for m, ops in plans.items():
        row = rows[m]
        correct, gc = rule_hits(ops, truth)
        row.update(
            matched=len(truth),
            complete=complete,
            correct=correct,
            gather=sum(t[0] == "gather" for t in truth),
            gather_correct=gc,
        )
        try:
            q = solve_local(p, ops) if ops else p
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as e:
            row.update(status="solver_failed", solver_failed=1)
            trace[m] = {"error": str(e)}
            continue
        motion = max(
            float(abs(q.panels[n].vertices - v.vertices).sum(axis=1).max())
            for n, v in p.panels.items()
        )
        if not motion <= 10.00001 or keys != sorted(pair(s.a, s.b) for s in q.stitches):
            raise ValueError("Budget or topology changed")
        bad = {j for j, t in enumerate(truth) if residual(q, t) > 3}
        # No topology or control point changes. Identical vertices imply identical solver outputs.
        identity = tuple(q.panels[n].vertices.tobytes() for n in p.panels)
        if identity not in cache:
            report, _, seen = checked(q, grade)
            shape = geom if not motion else panel_iou_cd(q, gt)
            f1 = stitch_f1(q, gt, matching=shape)["f1"]
            cache[identity] = (
                int(bool(truth) and seen == set(keys) and t2_from_report(report)),
                shape["iou_mean"],
                shape["cd_mm_mean"],
                f1,
            )
        t2, iou, cd, f1 = cache[identity]
        row.update(
            status="ok" if truth else "no_match",
            t2=t2,
            strict=complete * t2,
            directed=int(complete and not bad),
            exact_directed=int(complete and not bad and int(topology["same_exact"])),
            over=len(bad),
            fixed=len(bad0 - bad),
            harmed=len(bad - bad0),
            moved=int(motion > 1e-7),
            motion=motion,
            iou=iou,
            f1=f1,
            cd_mm=cd,
        )
        if m == "declared" and (
            t2 != int(base["t2"]) or len(bad) != int(base["failed"])
        ):
            raise ValueError("Declared solve changed")
        if m == "raw" and t2 != int(topology["t2"]):
            raise ValueError("Raw T2 changed")
        trace[m] = {"failed_indices": sorted(bad), "pattern": q.to_json()}
    return list(rows.values()), trace


def run(root, audit, predictions, out, pilot):
    metadata = read(predictions / "protocol.json")
    expected = list(PILOT if pilot else range(1, 454))
    path = predictions / "predictions.json"
    if (
        metadata["pilot"] != pilot
        or metadata["archive"] != ARCHIVE
        or digest(path) != metadata["predictions"]
    ):
        raise ValueError("Wrong cohort")
    preds = read(path)
    if [p["rank"] for p in preds] != expected:
        raise ValueError("Incomplete predictions")
    sources = [Path("reports") / f"generated_{k}_453.csv" for k in ("reach", "novelty")]
    tables = []
    for f in sources:
        with f.open() as stream:
            tables.append({int(r["rank"]): r for r in csv.DictReader(stream)})
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "pred": digest(predictions / "protocol.json"),
            "references": digest(audit / "all/protocol.json"),
            "solver": digest(Path(__file__).with_name("solve_local_seam_graph.py")),
            "counts": [digest(f) for f in sources],
        },
    )
    results = []
    for (i, status, case), pred in zip(inputs(root, audit, pilot), preds, strict=True):
        file = out / f"trace_{i:03d}.json"
        if not file.exists():
            rows, trace = evaluate(i, status, case, pred, tables[0][i], tables[1][i])
            record_json(file, json.loads(compact({"rows": rows, "results": trace})))
        block = read(file)["rows"]
        if [r["method"] for r in block] != list(ALL) or any(
            r["rank"] != i for r in block
        ):
            raise ValueError("Bad replay")
        results.extend(block)
        if i % 20 == 0:
            print(i, flush=True)
    write(out / "counts.csv", results)
    print(
        len(results),
        {m: sum(r["t2"] for r in results if r["method"] == m) for m in ALL},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "audit", "predictions", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
