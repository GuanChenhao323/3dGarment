"""Join Joint boundary mismatches to outcomes for the original Free drawing."""

import argparse
import json
import sys
from pathlib import Path

from audit_total_masks import profile
from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_anonymous_beam import shape
from score_coupled_images import cohort
from stitch_topology import structure

FIELDS = (
    "incidence",
    "oriented",
    "complete",
    "verified",
    "full_kind",
    "full_rule",
    "joint",
)
STAGES = ("panels", "degrees", "sizes", "positions", "links", "exact")


def run(root, paired, refs, first):
    private(root)
    truth = cohort(paired, refs)
    paths = {
        "bounded_grade": "grade_bounded_centers",
        "plans_degree": "plan_mask_degrees",
        "grade_total": "constrain_stitch_total",
        "topology": "grade_conditional_links",
    }
    src = {k: inputs(root / k, "all", v) for k, v in paths.items()}
    if not (
        src["grade_total"][0]["refs"] == digest(refs)
        and src["plans_degree"][0]["paired"] == digest(paired / "paired.json")
        and src["bounded_grade"][0]["sources"]["topology"]
        == digest(root / "topology/all/done.json")
    ):
        raise ValueError("Wrong run")
    table = {k: dict(stage=k, n=0, **dict.fromkeys(FIELDS, 0)) for k in STAGES}
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        d = {k: checked(root / k, src[k][1], i) for k in paths}
        s = d["bounded_grade"]["scores"]["free"]
        g = d["grade_total"]["results"]["joint"]
        if not (
            d["grade_total"]["input"] == src["plans_degree"][1][name]
            and d["bounded_grade"]["input"]["topology"] == src["topology"][1][name]
            and d["plans_degree"]["input"] == d["topology"]["input"][0]
            and d["topology"]["results"]["joint"] == g
            and all(g[j] == s[j] for j in ("exact", "oriented", "incidence"))
            and d["grade_total"]["tags"] == d["bounded_grade"]["tags"]
        ):
            raise ValueError("Unpaired record")
        a = profile(shape(d["plans_degree"]["plans"]["joint"]["actions"]))
        b = profile(structure(json.loads(truth[i - 1]["geometry_text"])))
        stage = next(
            (k for k in a if a[k] != b[k]), "links" if not g["exact"] else "exact"
        )
        if g["exact"] and stage != "exact":
            raise ValueError("Exact graph failed invariant")
        row = table[stage]
        row["n"] += 1
        for k in FIELDS:
            row[k] += s[k]
    return render(list(table.values()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--first", action="store_true")
    mode.add_argument("--published", action="store_true")
    a = p.parse_args()
    raw = run(a.root, a.paired, a.refs, a.first)
    if a.published:
        if raw != Path("reports/boundary_outcomes.csv").read_bytes():
            raise ValueError("Changed outcomes")
        print("verified Free outcomes by boundary mismatch")
    else:
        sys.stdout.buffer.write(raw)
