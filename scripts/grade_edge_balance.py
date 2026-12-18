"""Score paired length predictions against the original independent correspondence."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from draw_port_stream import checked
from edge_balance_tables import tables
from grade_program_peers import LOOK, study
from paired_controls import references
from paired_program_peers import archive, operations
from predict_edge_balance import PLAN, role
from predict_stitch_program import digest
from score_rule_recovery import agreement, expected
from score_stitch_program import reference
from seam_fragments import signature
from seam_reach import floor_error

from sewable.check.seamline import seam_line_residual
from sewable.gen.stitch_program import compact

PRED = "cf4990c8fbe49f4cdef877c74ccfe30a90b116fc29dff1efff8cf5a164ba7c60"


def evaluate_lengths(kind, value, flip, truth, x):
    a, b = x[::-1] if flip else x
    bound = floor_error(
        [kind, None, None, value], (max(0, a - 20), a + 20), (max(0, b - 20), b + 20)
    )
    return {
        "hit": int(seam_line_residual(kind, a, b, value) <= 3),
        "blocked": int(bound > 3.000001),
        "error": sum(abs(u - v) for u, v in zip(truth, x, strict=True)),
    }


def audit(i, text, item, old, pred, target):
    s = old["results"]["program_emitted"]
    items = []
    summary = {
        "rejected": s["generation_rejected"],
        "complete": s["complete"],
        "predicted": len(pred),
        "floored": sum(min(r["lengths"]["raw"]) < 0.1 for r in pred.values()),
        "items": items,
    }
    if summary["rejected"]:
        if pred or "invalid" not in item:
            raise ValueError("Different rejection")
        return summary
    gt, graph = target
    truth = expected(gt, graph)
    ops = {compact(pair(*op[1:3])): op for op in operations(item, "emitted")}
    if ops.keys() != pred.keys():
        raise ValueError("Missing addresses")
    links = old["proof"]["program"]["initial"]
    seen = set()
    for j, (stitch, l) in enumerate(
        zip(json.loads(text)["stitches"], links, strict=True)
    ):
        if l["stitch"] != j or l["source"] not in ("gt_match", "unmatched"):
            raise ValueError("Changed map")
        if l["source"] == "unmatched":
            continue
        a, b = map(tuple, stitch[:2])
        u, v = map(tuple, l["gt"])
        if a > b:
            a, b, u, v = b, a, v, u
        key = compact((a, b))
        if pair(u, v) in seen:
            raise ValueError("Duplicate match")
        seen.add(pair(u, v))
        kind, d, t, length = truth[pair(u, v)]
        flip = d == v
        right = agreement(kind, t, length, ops[key], b if flip else a)
        correct = right.get("three", 0)
        side = right.get("side", 0)
        r = pred[key]
        donor = r["other"]
        if role(ops[key]) != r["emitted"]:
            raise ValueError("Wrong instruction")
        real = [gt.edge(ref).length() for ref in (u, v)]
        z = {
            m: evaluate_lengths(kind, t, flip, real, x) for m, x in r["lengths"].items()
        }
        tags = [
            "all",
            kind,
            "correct" if correct else "wrong_amount" if side else "wrong_role",
        ]
        if kind == "gather" and abs(t - 1.1) > 1e-6:
            tags.append("nondefault")
        different = int(r["lengths"]["shift"] != r["lengths"]["emitted"])
        if different:
            tags.append("different")
        items.append(
            {
                "key": key,
                "tags": tags,
                "shifted": int(donor != i),
                "different": different,
                "role": side,
                "correct": correct,
                "scores": z,
                "truth": real,
                "kind": kind,
                "flip": flip,
                "value": t,
            }
        )
    if (
        len(items) != s["matched"]
        or sum(v["correct"] for v in items) != s["correct"]
        or sum(v["role"] for v in items) != s["side"]
    ):
        raise ValueError("Assignment drift")
    return summary


def run(val, refs, draw, lookup, root, first, published):
    cases, texts, df, lf = study(val, refs, draw, lookup)
    base = root / "edge_balance/predict"
    meta, idx = inputs(base, "all", "predict_edge_balance")
    if digest(base / "all/done.json") != PRED or digest(PLAN) != meta["plan"]:
        raise ValueError("Different experiment")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "pred": PRED,
        "lookup": LOOK,
        "refs": digest(refs),
        "plan": meta["plan"],
        "helpers": {
            **meta["helpers"],
            **signature(
                (
                    "predict_edge_balance",
                    "edge_balance_tables",
                    "grade_program_peers",
                    "paired_controls",
                    "seam_reach",
                    "score_rule_recovery",
                )
            ),
        },
        "formula": digest(Path("sewable/check/seamline.py")),
    }
    out = root / "edge_balance/grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Table drift")
        print("Verified length predictions")
        return
    targets = references(cases[:8] if first else cases, "val", refs)

    def evaluate(i, name):
        p = checked(base, idx, i)
        old = checked(lookup, lf, i)
        d = checked(draw, df, i)
        c = cases[i - 1]
        if (
            old["input"] != df[name]
            or p["input"] != df[name]
            or c["design_id"] != d["design"]
        ):
            raise ValueError("Different data")
        details = audit(
            i,
            texts[i - 1],
            d["drawings"]["program"],
            old,
            p["predictions"],
            reference(targets[c["garment_id"]]),
        )
        return {"input": [df[name], lf[name], idx[name]], **details}

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("val", "refs", "draw", "lookup", "root"):
        p.add_argument(k, type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
