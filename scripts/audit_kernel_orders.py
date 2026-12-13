"""Partition oriented choices by loss stage and estimate paired fidelity intervals."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_sewn_order import sewn
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_runs import effect
from score_live_address import cohorts
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval

ARMS = ("base", "hybrid", "order")
METRICS = (
    "iou_ppm",
    "f1_ppm",
    "verified",
    "exact_verified",
    "t2",
    "exact",
    "oriented",
    "complete",
)


def stages(graph, ref, s):
    oriented = int(sewn(graph, True) == sewn(ref, True))
    exact = int(contour_key(*graph) == contour_key(*ref))
    collapsed = int(contour_key(*graph, True) == contour_key(*ref, True))
    if (
        not exact <= collapsed <= oriented
        or oriented != s["oriented"]
        or exact != s["exact"]
    ):
        raise ValueError("Different topology")
    return {
        "oriented": oriented,
        "gap_location": oriented - collapsed,
        "gap_count": collapsed - exact,
        "exact": exact,
        "partial": oriented * (1 - s["complete"]),
        "exact_partial": exact * (1 - s["complete"]),
        "directed_fail": oriented * (s["complete"] - s["directed"]),
        "cut_fail": oriented * (s["directed"] - s["cut_directed"]),
        "rematch_fail": oriented * (s["cut_directed"] - s["stable_cut"]),
        "checker_fail": oriented * (s["stable_cut"] - s["verified"]),
        "verified": oriented * s["verified"],
        "verified_without_order": (1 - oriented) * s["verified"],
    }


def report(rows, first):
    table = []
    tests = []
    for tag, g in [("pilot", rows)] if first else cohorts(rows):
        for m in ARMS:
            totals = {k: sum(r["stage"][m][k] for r in g) for k in g[0]["stage"][m]}
            table.append({"support": tag, "n": len(g), "method": m, **totals})
        if tag not in ("total", "unseen", "new_order", "unseen_other"):
            continue
        for a, b in (("order", "base"), ("hybrid", "base"), ("order", "hybrid")):
            delta = np.array(
                [
                    [
                        (r["scores"][a][k] - r["scores"][b][k])
                        / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for r in g
                ]
            )
            for k, col, ci in zip(METRICS, delta.T, interval(delta), strict=True):
                tests.append(effect(tag, a, b, k, col, ci))
    return {"stages.csv": table, **({"pairs.csv": tests} if tests else {})}


def run(paired, refs, draw, grade, out, first):
    _, df = inputs(draw, "all", "draw_kernel_orders")
    m, h = inputs(grade, "all", "grade_kernel_orders")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or m["inputs"][0] != digest(draw / "all/done.json")
        or m["refs"] != digest(refs)
    ):
        raise ValueError("Different cohort")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **m["helpers"],
                **signature(
                    (
                        "grade_kernel_orders",
                        "score_joint_runs",
                        "summarize_visual_mates",
                        "score_coupled_images",
                    )
                ),
            },
            "grade": digest(grade / "all/done.json"),
            "paired": digest(paired / "paired.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs)[: 8 if first else 500], 1):
        f = f"case_{i:03d}.json"
        d = checked(draw, df, i)
        g = checked(grade, h, i)
        if g["input"][0] != df[f]:
            raise ValueError("Changed case")
        target = structure(json.loads(ref["geometry_text"]))
        stage = {
            k: stages(shape(d["actions"][k]), target, g["scores"][k]) for k in ARMS
        }
        row = {
            "source": stamp,
            "rank": i,
            "input": h[f],
            "stage": stage,
            **{k: g[k] for k in ("unseen", "novel", "population")},
        }
        record_json(out / f, row)
        files[f] = digest(out / f)
        rows.append({**row, "scores": g["scores"]})
    finish(out, "first" if first else "all", files, report(rows, first))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "draw", "grade", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
