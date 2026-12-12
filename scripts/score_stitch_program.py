"""Independent paired E1 scoring with a fixed reference map per generated pattern."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from predict_stitch_program import collect, digest, read, record_json
from solve_local_seam_graph import solve_local
from trace_sparse_repairs import seam_checks

from sewable.check import check_pattern
from sewable.eval.metrics import panel_iou_cd, stitch_f1
from sewable.eval.sewability import intent_transfer, schema_rejection, t2_from_report
from sewable.eval.stats import mcnemar
from sewable.gen.schema import text_to_pattern
from sewable.gen.stitch_program import ARMS, _unique, compact, decode

METHODS = {
    "geometry": ("raw", "equal", "declared"),
    "program": ("raw", "equal", "predicted", "declared"),
}
ERRORS = (ValueError, TypeError, IndexError, KeyError, OverflowError, RecursionError)


def blank(rank, arm, method):
    return {
        "rank": rank,
        "arm": arm,
        "method": method,
        "status": "generation_rejected",
        "t2": 0,
        "strict": 0,
        "iou": 0.0,
        "f1": 0.0,
        "cd_mm": None,
        "n_pred": 0,
        "n_gt": 0,
        "matched": 0,
        "unmatched": 0,
        "missing": 0,
        "complete": 0,
        "checked": 0,
        "repair": 0,
        "harm": 0,
        "gather_repair": 0,
        "gather_harm": 0,
        "max_l1_mm": None,
        "attempted": 0,
        "moved": 0,
        "solver_failed": 0,
        "t0_fail": 0,
        "t1_fail": 0,
    }


def parse_output(text, arm):
    """Diagnostic geometry can survive invalid labels. The predicted method cannot."""
    obj = json.loads(text, object_pairs_hook=_unique)
    if arm == "program" and isinstance(obj, dict):
        obj.pop("relations", None)
    geom, _ = decode(compact(obj), "geometry")
    p, _, issues = text_to_pattern("{}", geometry_text=geom)
    # SGSL can silently substitute a line for a malformed edge. Reject such changes in both arms.
    if any(
        "replaced by" in s
        or "padded with" in s
        or "edges dropped" in s
        or "bad explicit endpoints" in s
        for s in issues
    ):
        raise ValueError("Geometry required substitution")
    if not all(
        math.isfinite(e.length()) for panel in p.panels.values() for e in panel.edges
    ):
        raise ValueError("Non-finite geometry")
    if arm == "geometry":
        return p, None, None
    try:
        g, rels = decode(text, arm)
        if g != geom:
            raise ValueError("Inconsistent geometry")
        ops = json.loads(rels)["constraints"]
        return p, sorted(ops, key=lambda s: pair(*s[1:3])), None
    except ERRORS as exc:
        return p, None, str(exc)


def reference(ref):
    p, g, _ = text_to_pattern(
        ref["messages"][-1]["content"][0]["text"],
        geometry_text=ref["geometry_text"],
        provenance="harvested",
    )
    if p.meta["rejected"] or schema_rejection(p, g):
        raise ValueError("Invalid independent reference")
    return p, g


def checked(p, grade):
    report = check_pattern(p, grade).to_json()
    checks = seam_checks(report["items"])
    valid = {k for k, x in checks.items() if x["status"] in ("pass", "warn")}
    return report, valid, set(checks)


def matched_ops(grade):
    ops = []
    for c in grade.constraints:
        if c.meta.get("source") != "gt_match":
            continue
        a = c.args
        op = [c.type, a["a"], a["b"]]
        if c.type != "seam_equal":
            op.append(a["r" if c.type == "gather" else "r_max"])
        ops.append(op)
    return sorted(ops, key=lambda s: pair(*s[1:3]))


def assess(rank, arm, text, gt, truth):
    rows = {m: blank(rank, arm, m) for m in METHODS[arm]}
    trace = {"arms": {}}
    for row in rows.values():
        row.update(n_gt=len(gt.stitches), missing=len(gt.stitches))
    try:
        p, pred, reason = parse_output(text, arm)
    except ERRORS as exc:
        trace["invalid"] = str(exc)
        return list(rows.values()), trace
    trace["relation_error"] = reason
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    geom = panel_iou_cd(p, gt)
    counts = stitch_f1(p, gt, matching=geom)
    grade, info = intent_transfer(p, gt, truth, matching=geom)
    oracle = matched_ops(grade)
    matched = {pair(*op[1:3]) for op in oracle}
    gathers = {pair(*op[1:3]) for op in oracle if op[0] == "gather"}
    if (
        info["n_declared"]
        or len(matched) != info["n_gt_match"]
        or len(matched) > counts["tp"]
        or len(keys) != len(set(keys))
    ):
        raise ValueError("Invalid correspondence")
    complete = int(len(matched) == len(keys) == len(gt.stitches) > 0)
    trace["reference_map"] = info["per_stitch"]
    base = checked(p, grade)
    ops = {
        "raw": [],
        "equal": [["seam_equal", *k] for k in keys],
        "predicted": pred,
        "declared": oracle,
    }
    for m, row in rows.items():
        row.update(
            n_pred=len(keys),
            matched=len(matched),
            unmatched=len(keys) - len(matched),
            missing=len(gt.stitches) - len(matched),
            complete=complete,
        )
        if ops[m] is None:
            row["status"] = "relation_rejected"
            continue
        row["attempted"] = int(bool(ops[m]))
        try:
            out = solve_local(p, ops[m]) if ops[m] else p
        except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
            row.update(status="solver_failed", solver_failed=1)
            trace["arms"][m] = {"failure": str(exc), "operations": ops[m]}
            continue
        motion = max(
            float(np.abs(v.vertices - p.panels[n].vertices).sum(axis=1).max())
            for n, v in out.panels.items()
        )
        if (
            not motion <= 10.00001
            or sorted(pair(s.a, s.b) for s in out.stitches) != keys
        ):
            raise ValueError(
                "Solver violated common movement budget or reconnected seams"
            )
        report, valid, seen = base if out is p else checked(out, grade)
        checked_keys = matched & seen & base[2]
        fixed = (valid - base[1]) & checked_keys
        harmed = (base[1] - valid) & checked_keys
        scored = geom if out is p else panel_iou_cd(out, gt)
        f1 = counts if out is p else stitch_f1(out, gt, matching=scored)
        status = "ok" if matched else "no_match"
        success = int(bool(matched) and seen == set(keys) and t2_from_report(report))
        row.update(
            status=status,
            t2=success,
            strict=success * complete,
            checked=len(checked_keys),
            repair=len(fixed),
            harm=len(harmed),
            gather_repair=len(fixed & gathers),
            gather_harm=len(harmed & gathers),
            iou=scored["iou_mean"],
            f1=f1["f1"],
            cd_mm=scored["cd_mm_mean"],
            max_l1_mm=motion,
            moved=int(motion > 1e-7),
            t0_fail=int(report["summary"]["T0"]["status"] == "fail"),
            t1_fail=int(report["summary"]["T1"]["status"] == "fail"),
        )
        trace["arms"][m] = {
            "operations": ops[m],
            "pattern": out.to_json(),
            "report": report,
            "fixed": sorted(fixed),
            "harmed": sorted(harmed),
        }
    return list(rows.values()), trace


def summarize(rows, n):
    idx = {(r["rank"], r["arm"], r["method"]): r for r in rows}
    expected = {(i, a, m) for i in range(1, n + 1) for a in ARMS for m in METHODS[a]}
    if not n or len(rows) != len(idx) or set(idx) != expected:
        raise ValueError("Incomplete paired denominator")
    result = {}

    def group(arm, method):
        return [idx[i, arm, method] for i in range(1, n + 1)]

    for a in ARMS:
        for m in METHODS[a]:
            g = group(a, m)
            cd = [r["cd_mm"] for r in g if r["cd_mm"] is not None]
            result[f"{a}_{m}"] = {
                "n": n,
                "status": dict(Counter(x["status"] for x in g)),
                **{
                    k: sum(x[k] for x in g)
                    for k in (
                        "t2",
                        "strict",
                        "matched",
                        "missing",
                        "unmatched",
                        "checked",
                        "repair",
                        "harm",
                        "gather_repair",
                        "gather_harm",
                        "solver_failed",
                        "complete",
                        "moved",
                    )
                },
                "iou": sum(x["iou"] for x in g) / n,
                "f1": sum(x["f1"] for x in g) / n,
                "cd_mm": sum(cd) / len(cd) if cd else None,
                "cd_n": len(cd),
            }
    treatment = group("program", "predicted")
    control = group("geometry", "raw")
    result["primary"] = mcnemar(
        [r["t2"] for r in treatment], [r["t2"] for r in control]
    )
    return result


def run(predictions, refs, out):
    manifest = read(predictions / "inputs.json")
    cases = manifest["cases"]
    split = manifest["split"]
    if split not in ("val", "test") or (split == "test" and len(cases) != 2000):
        raise ValueError("Invalid cohort")
    left, geo = collect(predictions, "geometry", manifest)
    right, program = collect(predictions, "program", manifest)
    if {
        k: v
        for k, v in left.items()
        if k not in ("weights", "adapter", "arm", "config")
    } != {
        k: v
        for k, v in right.items()
        if k not in ("weights", "adapter", "arm", "config")
    } or left[
        "weights"
    ] == right[
        "weights"
    ]:
        raise ValueError("Mismatched inference conditions or identical adapters")
    wanted = {x["garment_id"] for x in cases}
    truth = {}
    with refs.open() as f:
        for ref in map(json.loads, f):
            gid = ref["garment_id"]
            if gid in wanted:
                if gid in truth:
                    raise ValueError("Duplicate reference")
                truth[gid] = ref
    if len(truth) != len(cases):
        raise ValueError("Reference manifest mismatch")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "reference": digest(refs),
            "geometry": left,
            "program": right,
            "score": digest(Path(__file__)),
            "transfer": digest(Path("sewable/eval/sewability.py")),
            "solver": digest(Path(__file__).with_name("solve_local_seam_graph.py")),
            "texts": [
                hashlib.sha256(compact(t).encode()).hexdigest() for t in (geo, program)
            ],
        },
    )
    rows = []
    for x, a, b in zip(cases, geo, program, strict=True):
        rank = x["rank"]
        r = truth[x["garment_id"]]
        if (
            r["split"] != split
            or r["design_id"] != x["design_id"]
            or r["images"] != x["images"]
        ):
            raise ValueError("Wrong reference design or image")
        gt, graph = reference(r)
        for arm, text in zip(ARMS, (a, b), strict=True):
            group, trace = assess(rank, arm, text, gt, graph)
            rows.extend(group)
            record_json(out / f"{arm}_{rank:04d}.json", json.loads(compact(trace)))
        print(rank, flush=True)
    summary = summarize(rows, len(cases))
    with (out / "scores.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    record_json(out / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("predictions", "refs", "out"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    run(args.predictions, args.refs, args.out)
