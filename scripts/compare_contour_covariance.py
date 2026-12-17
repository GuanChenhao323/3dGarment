"""Disentangle geometric reassignment from directed length changes after construction."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from check_plan_evidence import render
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from contour_covariance import ARMS
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_contour_covariance import FILES, LOCK, SUPPORT
from plan_conditional_links import private
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from summarize_visual_mates import interval

CONTROLS = tuple(k for k in ARMS if k != "full")
METRICS = ("complete", "safe", "clean", "cut_fail", "iou_ppm", "f1_ppm")
REASONS = ("rejected", "incomplete", "cut", "length")
MATCH = ("stable", "changed", "lost", "new", "absent")
FLOW = ("corrected", "introduced", "still_bad", "still_good")


def reason(z):
    if not z["valid"]:
        return "rejected"
    if not z["complete"]:
        return "incomplete"
    if z["cut_fail"]:
        return "cut"
    if z["over"]:
        return "length"
    return "clean"


def addresses(stitches, trace):
    if trace is None:
        return [None] * len(stitches)
    idx = {pair(*v[1:3]): i for i, v in enumerate(trace["ops"])}
    bad = set(trace["bad"])
    if len(idx) != len(trace["ops"]) or not bad <= set(idx.values()):
        raise ValueError("Inconsistent index")
    out = []
    for s, v in zip(stitches, trace["correspondence"], strict=True):
        if v["source"] == "unmatched":
            out.append(None)
        elif v["source"] == "gt_match":
            out.append((v["gt"], idx.pop(pair(*s[:2])) in bad))
        else:
            raise ValueError("Unexpected label")
    if idx:
        raise ValueError("Missing source address")
    return out


def contrast(a, b):
    counts = Counter()
    for x, y in zip(a, b, strict=True):
        if x is None:
            counts["absent" if y is None else "new"] += 1
        elif y is None:
            counts["lost"] += 1
        elif x[0] != y[0]:
            counts["changed"] += 1
        else:
            counts["stable"] += 1
            if x[1]:
                counts["still_bad" if y[1] else "corrected"] += 1
            else:
                counts["introduced" if y[1] else "still_good"] += 1
    return counts


def extract(row, blind, old):
    stitches = blind["drawings"]["no_ease"]["geometry"]["stitches"]
    mappings = {}
    for k, z in row["scores"].items():
        links = addresses(stitches, row["traces"][k])
        if (
            sum(x is not None for x in links) != z["matched"]
            or sum(x[1] for x in links if x is not None) != z["over"]
            or (reason(z) == "clean") != z["clean"]
            or bool(row["traces"][k]) != bool(z["valid"])
        ):
            raise ValueError("Unreconciled score")
        mappings[k] = links
    return {
        "scores": row["scores"],
        "tags": row["tags"],
        "label": old["exact"],
        "panels": len(blind["support"]),
        "sparse": sum(v < 2 for v in blind["support"]),
        "pairs": len(stitches),
        "changes": {k: contrast(mappings[k], mappings["full"]) for k in CONTROLS},
    }


def breakdown(rows, control):
    tally = Counter()
    for r in rows:
        tally.update(r["changes"][control])
        a, b = (reason(r["scores"][k]) for k in (control, "full"))
        if a != b and "clean" in (a, b):
            tally["gain_" + a if b == "clean" else "loss_" + b] += 1
    fields = (*MATCH, *FLOW, *(x + "_" + k for x in ("gain", "loss") for k in REASONS))
    if (
        sum(tally[k] for k in MATCH) != sum(r["pairs"] for r in rows)
        or sum(tally[k] for k in FLOW) != tally["stable"]
    ):
        raise ValueError("Unbalanced addresses")
    return {k: tally[k] for k in fields}


def tables(rows):
    effects = []
    flow = []
    training = []
    for tag, n in SUPPORT.items():
        part = [r for r in rows if tag in r["tags"]]
        if len(part) != n:
            raise ValueError("Lost cases")
        info = {"support": tag, "n": n}
        training.append(
            {
                **info,
                "panels": sum(r["panels"] for r in part),
                "sparse": sum(r["sparse"] for r in part),
                "affected": sum(bool(r["sparse"]) for r in part),
                "pairs": sum(r["pairs"] for r in part),
            }
        )
        cols = [(k, m) for k in CONTROLS for m in METRICS]
        delta = np.array(
            [
                [
                    (r["scores"]["full"][m] - r["scores"][k][m])
                    / (1e6 if m.endswith("_ppm") else 1)
                    for k, m in cols
                ]
                for r in part
            ]
        )
        grouped = cluster([r["label"] for r in part], delta)
        for j, ((k, m), ci, b) in enumerate(
            zip(cols, interval(delta), grouped, strict=True)
        ):
            effects.append(
                {
                    **info,
                    "vs": k,
                    "metric": m,
                    "higher": int(sum(delta[:, j] > 0)),
                    "lower": int(sum(delta[:, j] < 0)),
                    "delta_ppm": int(ci[0]),
                    "lo_ppm": int(ci[1]),
                    "hi_ppm": int(ci[2]),
                    "groups": b["groups"],
                    "positive": b["positive"],
                    "negative": b["negative"],
                    "group_lo_ppm": b["lo_ppm"],
                    "group_hi_ppm": b["hi_ppm"],
                }
            )
        for k in CONTROLS:
            flow.append({**info, "vs": k, **breakdown(part, k)})
    return {
        "covariance_effects.csv": effects,
        "covariance_addresses.csv": flow,
        "covariance_support.csv": training,
    }


def run(root, published):
    private(root)
    src = root / "covariance_grade"
    m, f = inputs(src, "all", "grade_contour_covariance")
    parents = ("contour_covariance", "typed_construction_grade")
    files = {k: inputs(root / k, "all", FILES[k])[1] for k in parents}
    if not all(
        digest(root / k / "all/done.json") == m["sources"][k] == LOCK[k]
        for k in parents
    ):
        raise ValueError("Wrong source")
    meta = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": {"covariance_grade": digest(src / "all/done.json")},
        "plan": digest(Path("docs/contour-covariance-analysis.md")),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    "grade_contour_covariance",
                    "cluster_plan_rules",
                    "summarize_visual_mates",
                    "check_plan_evidence",
                    "compare_visible_repairs",
                )
            ),
        },
    }
    rows = []
    for i in range(1, 501):
        r = checked(src, f, i)
        if not all(r["input"][k] == files[k][f"case_{i:03d}.json"] for k in parents):
            raise ValueError("Changed input")
        rows.append(extract(r, *(checked(root / k, files[k], i) for k in parents)))
    data = tables(rows)
    out = root / "covariance_report"
    if published:
        old, _ = inputs(out, "all", Path(__file__).stem)
        if meta != old or any(
            render(v) != p.read_bytes()
            for k, v in data.items()
            for p in (out / "all" / k, Path("reports") / k)
        ):
            raise ValueError("Changed tables")
        print("Verified paired covariance analysis")
        return
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", meta)
    finish(out, "all", {}, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
