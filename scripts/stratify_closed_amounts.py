"""Separate new matches from changed rule readouts across closure on the same plans."""

import argparse
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from read_closed_amounts import METHODS, STAGES
from score_coupled_images import cohort
from score_joint_runs import effect
from score_rule_recovery import expected, score
from score_stitch_program import reference
from seam_fragments import signature
from summarize_visual_mates import interval

FIELDS = (
    "complete",
    "matched",
    "t2",
    "verified",
    "joint",
    "strict",
    "generation_rejected",
    "correct",
    "gather",
    "ease",
    "full_rule",
    "iou_ppm",
    "f1_ppm",
)
PIN = ("all", "gather", "other_gather", "ease")
METRICS = (
    "verified",
    "joint",
    "t2",
    "strict",
    "correct",
    "pinned_all",
    "pinned_gather",
    "pinned_other_gather",
    "iou_ppm",
    "f1_ppm",
)
PAIRS = (
    ("free_original", "free_equal"),
    ("free_typed", "free_equal"),
    ("free_original", "free_typed"),
    ("closed_original", "closed_typed"),
    ("closed_measured", "free_measured"),
    ("closed_typed", "free_typed"),
)


def measure(r, d, g, ref):
    e = d["entry"]
    labels = expected(*reference(ref))
    ratios = [v[2] for v in labels.values() if v[0] == "gather"]
    tag = (
        "none"
        if not ratios
        else "other"
        if any(abs(x - 1.1) > 1e-6 for x in ratios)
        else "modal"
    )
    if g["gathers"] != tag:
        raise ValueError("Changed stratum")
    result = {}
    for stage in STAGES:
        row = r["results"][stage]
        for m in (*METHODS, "equal") if stage == "free" else METHODS:
            v = g["scores"]["post"] if m == "equal" else row["scores"][m]
            t = {k: v.get(k, 0) for k in FIELDS}
            if e["status"] == "ok":
                stitches = e["drafts"]["free"]["geometry"]["stitches"]
                init = g["proof"]["free"]["initial"]["correspondence"]
                if m == "equal":
                    ops = [["seam_equal", *pair(*s[:2])] for s in stitches]
                else:
                    ops = row["proof"]["requests"][m]
                conf = score(labels, stitches, ops, init)
                if conf["all"]["match"] != g["scores"]["post"]["matched"]:
                    raise ValueError("Different pinned assignment")
                for k in PIN:
                    t["pinned_" + k] = conf[k]["three"]
                if m == "equal":
                    t.update(
                        correct=conf["all"]["three"],
                        full_rule=conf["all"]["full_rule"],
                        joint=t["verified"] * conf["all"]["full_rule"],
                    )
                if stage == "free" and (
                    t["correct"] != t["pinned_all"]
                    or t["full_rule"] != conf["all"]["full_rule"]
                ):
                    raise ValueError("Failed free replay")
            else:
                if not t["generation_rejected"]:
                    raise ValueError("Uncounted generation failure")
                t.update(dict.fromkeys(("pinned_" + k for k in PIN), 0))
            t.update(
                n_gt=len(labels),
                target_gather=len(ratios),
                target_other=sum(abs(x - 1.1) > 1e-6 for x in ratios),
            )
            result[stage + "_" + m] = t
    for k in PIN:
        field = "pinned_" + k
        if result["closed_original"][field] != result["free_original"][field]:
            raise ValueError("Original changed despite fixed addresses")
    return {"gathers": tag, "support": g["support"], "methods": result}


def tables(rows):
    scores = []
    comparisons = []
    for tag in ("all", "none", "modal", "other", "seen", "unseen"):
        data = [
            r["methods"] for r in rows if tag in ("all", r["support"], r["gathers"])
        ]
        if not data:
            continue
        n = len(data)
        for m in data[0]:
            t = {k: sum(v[m][k] for v in data) for k in data[0][m]}
            for k in ("iou_ppm", "f1_ppm"):
                t[k] = round(t[k] / n)
            scores.append(dict(support=tag, n=n, method=m, **t))
        for a, b in PAIRS:
            z = np.array(
                [
                    [
                        (v[a][k] - v[b][k]) / (1e6 if k.endswith("_ppm") else 1)
                        for k in METRICS
                    ]
                    for v in data
                ]
            )
            for k, col, ci in zip(METRICS, z.T, interval(z), strict=True):
                comparisons.append(effect(tag, a, b, k, col, ci))
    return {"strata.csv": scores, "contrasts.csv": comparisons}


def run(paired, refs, draw, graded, control, out, first):
    paths = (draw, graded, control)
    part = "first" if first else "all"
    m, d = inputs(draw, "all", "draw_role_amount")
    g, h = inputs(graded, "all", "grade_role_amount")
    v, a = inputs(control, part, "read_closed_amounts")
    hashes = [digest(p / "all/done.json") for p in paths[:2]]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or m["paired"] != digest(paired / "paired.json")
        or g["refs"] != digest(refs)
        or g["source"] != hashes[0]
        or hashes != v["sources"]
    ):
        raise ValueError("Wrong archive")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": digest(control / "protocol.json"),
            "helpers": signature(
                (
                    "score_rule_recovery",
                    "score_joint_runs",
                    "summarize_visual_mates",
                    "grade_role_amount",
                    "read_closed_amounts",
                )
            ),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = read(out / "first/done.json") if not first else None
    files = {}
    group = []
    refs_by_rank = cohort(paired, refs)
    for i in range(113, 121 if first else 501):
        fname = f"case_{i:03d}.json"
        x, y, z = [checked(p, f, i) for p, f in zip(paths, (d, h, a), strict=True)]
        ref = refs_by_rank[i - 1]
        if not z["design"] == y["design"] == ref["design_id"] or y["input"] != d[fname]:
            raise ValueError("Changed design")
        if pilot and i <= 120:
            row = checked(out, pilot["files"], i)
            if row["input"] != a[fname]:
                raise ValueError("Changed pilot")
        else:
            row = dict(rank=i, source=stamp, input=a[fname], **measure(z, x, y, ref))
            record_json(out / fname, row)
        group.append(row)
        files[fname] = digest(out / fname)
    finish(out, part, files, tables(group))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("paired", "refs", "draw", "graded", "control", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--first", action="store_true")
    run(**vars(parser.parse_args()))
