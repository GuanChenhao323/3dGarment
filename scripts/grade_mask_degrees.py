"""Evaluate previously sealed degree supervision plans with the original graph metrics."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_predicted_masks import degrees
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import STRATA, tally
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_runs import effect
from score_prefix_beam import METRICS
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_mask_degrees import ARMS


def tables(rows):
    scores = []
    pairs = []
    metrics = (*METRICS, "degrees")
    for tag, n in STRATA.items():
        g = [r["results"] for r in rows if tag in r["tags"]]
        if len(rows) == 500 and len(g) != n:
            raise ValueError("Missing cases")
        if not g:
            continue
        for k in ARMS:
            totals = {f: sum(z[k][f] for z in g) for f in g[0][k]}
            scores.append(dict(support=tag, method=k, n=len(g), **totals))
        for a, b in (("degree", "weight"), ("degree", "joint"), ("weight", "joint")):
            diff = np.array([[z[a][f] - z[b][f] for f in metrics] for z in g])
            pairs.extend(
                effect(tag, a, b, f, col, ci)
                for f, col, ci in zip(metrics, diff.T, interval(diff), strict=True)
            )
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, root, first):
    private(root)
    plans = root / "plans_degree"
    top = root / "topology"
    m, pf = inputs(plans, "all", "plan_mask_degrees")
    b, bf = inputs(top, "all", "grade_conditional_links")
    if not (
        m["plan"] == digest(Path("docs/mask-degrees.md"))
        and m["paired"] == digest(paired / "paired.json")
        and b["refs"] == digest(refs)
    ):
        raise ValueError("Changed cohort")
    out = root / "grade_degree"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **m["helpers"],
                **b["helpers"],
                **signature(
                    (
                        "grade_conditional_links",
                        "audit_predicted_masks",
                        "plan_mask_degrees",
                    )
                ),
            },
            "archives": [digest(d / "all/done.json") for d in (plans, top)],
            "refs": b["refs"],
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "grade_mask_degrees")[1]
    truth = cohort(paired, refs)
    rows = []
    saved = {}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        d = checked(plans, pf, i)
        t = checked(top, bf, i)
        if d["input"] != t["input"][0]:
            raise ValueError("Different image")
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        base = d["plans"]["joint"]["actions"]
        results = {}
        for k in ARMS:
            plan = d["plans"][k]
            z = tally(plan, target, base)
            if k == "joint" and z != t["results"][k]:
                raise ValueError("Joint evaluation changed")
            z["degrees"] = int(
                bool(plan.get("actions"))
                and degrees(shape(plan["actions"])) == degrees(target)
            )
            if not z["incidence"] <= z["degrees"] <= z["both"]:
                raise ValueError("Degree identity")
            results[k] = z
        row = {
            "rank": i,
            "source": h,
            "input": [pf[name], bf[name]],
            "tags": t["tags"],
            "results": results,
        }
        if old and i in PILOT and checked(out, old, i) != row:
            raise ValueError("Replay changed")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
    finish(out, "first" if first else "all", saved, tables(rows))
    print("graded", len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
