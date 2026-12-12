"""Check fully generated designs against the independent validation declarations."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from score_stitch_program import checked, matched_ops, parse_output, reference
from score_visual_archive import blank, rule_hits
from seam_reach import impossible
from solve_local_seam_graph import residual, solve_local
from stitch_topology import contour_key, decoded
from summarize_visual_mates import write

from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import compact

ARMS = ("visual_geometry", "visual_program")
METHODS = ("raw", "equal", *ARMS, "declared")


def evaluate(i, source, rules, ref):
    gt, truth = reference(ref)
    if source["rank"] != i or rules["rank"] != i or source["status"] != rules["status"]:
        raise ValueError("Mixed predictions")
    rows = {
        m: {
            **blank(i, m, "generation_rejected"),
            "exact": 0,
            "n_pred": 0,
            "n_gt": len(gt.stitches),
            "blocked": 0,
            "ceiling": 0,
            "exact_ceiling": 0,
            "t0_fail": 0,
            "t1_fail": 0,
        }
        for m in METHODS
    }
    trace = {}
    if source["status"] != "ok":
        return list(rows.values()), trace
    g = source["geometry"]
    p, _, _ = parse_output(compact(g), "geometry")
    keys = {pair(s.a, s.b) for s in p.stitches}
    if len(keys) != len(p.stitches):
        raise ValueError("Ambiguous seam")
    exact = int(contour_key(*decoded(p)) == contour_key(*decoded(gt)))
    raw_shape = panel_iou_cd(p, gt)
    raw_f = stitch_f1(p, gt, matching=raw_shape)
    grade, info = intent_transfer(p, gt, truth, matching=raw_shape)
    ops = matched_ops(grade)
    if info["n_declared"] or len(ops) != info["n_gt_match"] or len(ops) > raw_f["tp"]:
        raise ValueError("Wrong grading source")
    complete = int(len(ops) == len(keys) == len(gt.stitches) > 0)
    before = {j for j, t in enumerate(ops) if residual(p, t) > 3}
    barriers = impossible(p, ops)
    plans = {
        "raw": [],
        "equal": [["seam_equal", *k] for k in sorted(keys)],
        "declared": ops,
    }
    for m in ARMS:
        _, pred, reason = parse_output(compact({**g, "relations": rules[m]}), "program")
        if pred is not None and [pair(*op[1:3]) for op in pred] != sorted(keys):
            raise ValueError("Reconnected prediction")
        plans[m] = pred
        if pred is None:
            trace[m] = {"error": reason}
    trace.update(
        oracle=ops,
        before=sorted(before),
        blocked=sorted(barriers),
        correspondence=info["per_stitch"],
    )
    cache = {}
    for m, r in rows.items():
        plan = plans[m]
        r.update(
            exact=exact,
            n_pred=len(keys),
            matched=len(ops),
            complete=complete,
            gather=sum(t[0] == "gather" for t in ops),
            blocked=len(barriers),
            ceiling=int(complete and not barriers),
            exact_ceiling=int(complete and exact and not barriers),
        )
        if plan is None:
            r["status"] = "relation_rejected"
            continue
        r["correct"], r["gather_correct"] = rule_hits(plan, ops)
        try:
            q = solve_local(p, plan) if plan else p
        except (
            ValueError,
            ArithmeticError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as exc:
            trace[m] = {"error": str(exc)}
            r.update(status="solver_failed", solver_failed=1)
            continue
        motion = max(
            float(np.abs(v.vertices - p.panels[k].vertices).sum(1).max())
            for k, v in q.panels.items()
        )
        if not motion <= 10.00001 or decoded(q) != decoded(p):
            raise ValueError("Out of budget")
        bad = {j for j, t in enumerate(ops) if residual(q, t) > 3}
        if not barriers <= bad:
            raise ValueError("Certified error fixed")
        identity = tuple(q.panels[k].vertices.tobytes() for k in p.panels)
        if identity not in cache:
            report, _, seen = checked(q, grade)
            t2 = int(bool(ops) and seen == keys and t2_from_report(report))
            shape = panel_iou_cd(q, gt) if motion else raw_shape
            f1 = stitch_f1(q, gt, matching=shape) if motion else raw_f
            cache[identity] = (
                t2,
                shape["iou_mean"],
                shape["cd_mm_mean"],
                f1["f1"],
                *[int(report["summary"][k]["status"] == "fail") for k in ("T0", "T1")],
            )
        t2, iou, cd, f1, t0, t1 = cache[identity]
        r.update(
            status="ok" if ops else "no_match",
            t2=t2,
            strict=t2 * complete,
            directed=int(complete and not bad),
            exact_directed=int(complete and exact and not bad),
            over=len(bad),
            fixed=len(before - bad),
            harmed=len(bad - before),
            moved=int(motion > 1e-7),
            motion=motion,
            iou=iou,
            f1=f1,
            cd_mm=cd,
            t0_fail=t0,
            t1_fail=t1,
        )
        trace[m] = {
            "bad": sorted(bad),
            "vertices": {
                k: v.vertices.tolist()
                for k, v in q.panels.items()
                if not np.array_equal(v.vertices, p.panels[k].vertices)
            },
        }
    return list(rows.values()), trace


def run(paired, refs, contours, rules, out, pilot):
    cfg = read(paired / "paired.json")
    drawings = read(contours / "protocol.json")
    info = read(rules / "protocol.json")
    val = paired / "geometry.val.jsonl"
    if (
        info["pilot"] != pilot
        or drawings["pilot"] != pilot
        or info["drawing"] != digest(contours / "protocol.json")
        or digest(contours / "predictions.json") != drawings["predictions"]
        or info["rules"] != digest(rules / "rules.json")
        or digest(val) != cfg["val"]["geometry"]["sha256"]
        or digest(refs) != cfg["val"]["source_sha256"]
    ):
        raise ValueError("Input differs from frozen validation")
    n = 32 if pilot else 500
    cases = list(islice(records(val), n))
    wanted = {x["garment_id"] for x in cases}
    lookup = {}
    for r in records(refs):
        key = r["garment_id"]
        if key in wanted:
            if key in lookup:
                raise ValueError("Duplicate reference")
            lookup[key] = r
    if len(lookup) != n:
        raise ValueError("Missing reference")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "pilot": pilot,
            "paired": digest(paired / "paired.json"),
            "rules": digest(rules / "protocol.json"),
            "scripts": {
                str(k): digest(Path(k))
                for k in (
                    "scripts/score_incidence_rules.py",
                    "scripts/score_stitch_program.py",
                    "scripts/seam_reach.py",
                    "scripts/solve_local_seam_graph.py",
                    "sewable/eval/sewability.py",
                    "sewable/eval/metrics.py",
                )
            },
        },
    )
    rows = []
    inputs = zip(
        cases,
        read(contours / "predictions.json"),
        read(rules / "rules.json"),
        strict=True,
    )
    for i, (case, source, proposal) in enumerate(inputs, 1):
        ref = lookup[case["garment_id"]]
        if ref["split"] != "val" or any(
            case[k] != ref[k] for k in ("design_id", "images", "split")
        ):
            raise ValueError("Substituted reference")
        path = out / f"case_{i:03d}.json"
        if not path.exists():
            group, trace = evaluate(i, source, proposal, ref)
            record_json(path, json.loads(compact({"rows": group, "trace": trace})))
        group = read(path)["rows"]
        if [(r["rank"], r["method"]) for r in group] != [(i, m) for m in METHODS]:
            raise ValueError("Bad checkpoint")
        rows.extend(group)
        if i % 10 == 0:
            print(i, flush=True)
    write(out / "scores.csv", rows)
    print("complete", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "contours", "rules", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
