"""Sensitivity to duplicated target graphs and to selection among length controls."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from audit_closure_support import codes
from check_plan_evidence import render
from cluster_ease_sweep import group_effect
from cluster_plan_rules import cluster
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_coupled_images import cohort


def explain(a, b):
    if a["joint"] == b["joint"]:
        return "same"
    winner, other = (a, b) if a["joint"] else (b, a)
    if (
        winner["gather_hits"] != other["gather_hits"]
        or not winner["verified"] == other["verified"] == 1
    ):
        raise ValueError("Changed geometry or gather")
    delta = [winner[k] - other[k] for k in ("plain_hits", "ease_hits")]
    if min(delta) < 0 or sum(delta) != winner["correct"] - other["correct"]:
        raise ValueError("Non-nested errors")
    return ("self", "plain", "ease", "both")[int(delta[0] > 0) + 2 * int(delta[1] > 0)]


def run(root, paired, refs, first):
    private(root)
    folder = root / "audit_ease"
    m, f = inputs(folder, "all", "audit_joint_ease")
    if m["paired"] != digest(paired / "paired.json") or m["refs"] != digest(refs):
        raise ValueError("Changed targets")
    truth = cohort(paired, refs)
    scores = []
    labels = []
    for i in PILOT if first else range(1, 501):
        scores.append(checked(folder, f, i)["scores"])
        labels.append(codes(json.loads(truth[i - 1]["geometry_text"])))
    summaries = []
    drivers = []
    controls = ("measured", "histogram", "ease_count", "lookup", "separate")
    for b in controls:
        for k in ("gain", "loss"):
            choices = [
                explain(s["interval"], s[b])
                for s in scores
                if s["interval"]["joint"] - s[b]["joint"] == (1 if k == "gain" else -1)
            ]
            drivers.append(
                dict(
                    control=b,
                    direction=k,
                    n=len(choices),
                    **{f: choices.count(f) for f in ("plain", "ease", "both", "self")},
                )
            )
    values = np.array(
        [[s[k]["joint"] for k in ("interval", *controls)] for s in scores]
    )
    for scope in ("exact", "runs"):
        groups = [s[scope] for s in labels]
        contrasts = cluster(groups, values[:, 0:1] - values[:, 1:])
        for b, stats in zip(controls, contrasts, strict=True):
            summaries.append(dict(scope=scope, control=b, **stats))
    robust = []
    for scope in ("design", "exact", "runs"):
        groups = (
            list(range(len(labels)))
            if scope == "design"
            else [s[scope] for s in labels]
        )
        z = group_effect(groups, values[:, :4])
        best = controls[z.pop("minimum")]
        robust.append(dict(scope=scope, best=best, **z))
    return {"cluster": summaries, "drivers": drivers, "strongest": robust}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    args = p.parse_args()
    for k, v in run(args.root, args.paired, args.refs, args.first).items():
        if args.published:
            if render(v) != Path(f"reports/joint_ease_{k}.csv").read_bytes():
                raise ValueError("Changed results " + k)
            print("verified", k)
        else:
            sys.stdout.buffer.write(render(v))
