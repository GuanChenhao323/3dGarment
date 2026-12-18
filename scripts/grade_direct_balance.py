"""Attribute independent length hits to the source of a direct instruction."""

import argparse
import json
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from direct_balance_controls import METHODS, PLAN
from draw_port_stream import checked
from grade_edge_balance import evaluate_lengths
from paired_program_peers import DEVELOPMENT, archive, locked
from predict_stitch_program import digest
from score_program_balance import GRADED
from score_rule_recovery import agreement
from seam_fragments import signature

DIRECT = "6b46df8436fa118ea079c4047f6f82cf1d5830466e2eec31e998104e791a9ee2"


def measure(x, r):
    a, b = json.loads(x["key"])
    d = b if x["flip"] else a
    length = x["truth"][int(not x["flip"])]
    detail = {}
    for m in METHODS:
        z = r["variants"][m]
        kind = x["kind"]
        value = x["value"]
        hits = agreement(kind, value, length, z["op"], tuple(d)).get("three", 0)
        s = evaluate_lengths(kind, value, x["flip"], x["truth"], z["lengths"])
        if m == "emitted" and (s != x["scores"]["direct"] or hits != x["correct"]):
            raise ValueError("Different direct or emitted hit")
        detail[m] = {"correct": hits, "both": int(hits and s["hit"]), **s}
    return {
        "key": x["key"],
        "kind": x["kind"],
        "scores": detail,
        **{k: r[k] for k in ("compatible", "changed", "rotated")},
    }


def tables(rows):
    if [r["rank"] for r in rows] != list(range(1, 501)):
        raise ValueError("Changed cohort")
    entries = [x for r in rows for x in r["items"]]
    base = {
        "n": len(rows),
        "rejected": sum(r["rejected"] for r in rows),
        "complete": sum(r["complete"] for r in rows),
        "matched": len(entries),
        **{k: sum(x[k] for x in entries) for k in ("compatible", "changed", "rotated")},
    }
    if (base["matched"], base["complete"], base["rejected"]) != (7632, 126, 32):
        raise ValueError("Different cases")
    z = {}
    flags = {}
    detail = []
    pairs = []
    for m in METHODS:
        flags[m] = [
            {
                k: int(r["complete"] and all(x["scores"][m][k] for x in r["items"]))
                for k in ("hit", "correct", "both")
            }
            for r in rows
        ]
        score = {k: sum(v[k] for v in flags[m]) for k in ("hit", "correct", "both")}
        z[m] = {
            "method": m,
            **base,
            "length_sets": score["hit"],
            "request_sets": score["correct"],
            "both_sets": score["both"],
            "length_only": score["hit"] - score["both"],
            "request_only": score["correct"] - score["both"],
        }
        for kind in ("all", "seam_equal", "ease", "gather"):
            g = [x["scores"][m] for x in entries if kind in ("all", x["kind"])]
            detail.append(
                {
                    "method": m,
                    "kind": kind,
                    "n": len(g),
                    **{
                        k: sum(a[k] for a in g)
                        for k in ("hit", "correct", "both", "blocked")
                    },
                    "mae_um": round(sum(v["error"] for v in g) * 500 / len(g)),
                }
            )
        if m != "emitted":
            continue
        if score["hit"] != 76 or score["correct"] != 67:
            raise ValueError("Wrong replay")
    for m in METHODS:
        if m == "emitted":
            continue
        for k in ("hit", "correct", "both"):
            delta = [
                x[k] - y[k] for x, y in zip(flags["emitted"], flags[m], strict=True)
            ]
            pairs.append(
                {
                    "control": m,
                    "criterion": k,
                    "gain": delta.count(1),
                    "loss": delta.count(-1),
                }
            )
    if z["prior"]["request_sets"] != 71 or z["procedure"]["request_sets"] != 64:
        raise ValueError("Wrong controls")
    return {
        "direct_balance_scores.csv": list(z.values()),
        "direct_balance_seams.csv": detail,
        "direct_balance_pairs.csv": pairs,
    }


def run(val, root, first, published):
    locked(val / "graded.json", DEVELOPMENT)
    b = root / "edge_balance"
    pred = b / "direct"
    grade = b / "grade"
    if (
        digest(pred / "all/done.json") != DIRECT
        or digest(grade / "all/done.json") != GRADED
    ):
        raise ValueError("Wrong archive")
    a, df = inputs(pred, "all", "direct_balance_controls")
    c, gf = inputs(grade, "all", "grade_edge_balance")
    if a["plan"] != digest(PLAN) or a["pred"] != c["pred"]:
        raise ValueError("Changed protocol")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "pred": DIRECT,
        "grade": GRADED,
        "plan": a["plan"],
        "helpers": {
            **a["helpers"],
            **c["helpers"],
            **signature(("direct_balance_controls", "score_program_balance")),
        },
    }
    out = pred / "grade"
    if published:
        prev, f = inputs(out, "all", Path(__file__).stem)
        t = tables([checked(out, f, i) for i in range(1, 501)])
        if prev != stamp or any(
            render(v) != p.read_bytes()
            for k, v in t.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Different results")
        print("Verified direct source effects")
        return

    def evaluate(i, name):
        d = checked(pred, df, i)
        g = checked(grade, gf, i)
        if d["input"][:2] != g["input"][::2] or len(d["items"]) != g["predicted"]:
            raise ValueError("Different predictions")
        items = [measure(x, d["items"][x["key"]]) for x in g["items"]]
        return {
            "input": [df[name], gf[name]],
            "complete": g["complete"],
            "rejected": g["rejected"],
            "items": items,
        }

    archive(out, stamp, first, evaluate, tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("val", type=Path)
    p.add_argument("root", type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--first", action="store_true")
    g.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
