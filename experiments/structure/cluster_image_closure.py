"""Resample development contours, preserving alternatives on the same image."""

import argparse
import json
from pathlib import Path

from audit_closure_support import KINDS, codes
from cluster_plan_rules import cluster

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as model
from experiments.structure import image_closure as src

STUDY = "cluster_image_closure"
SPEC = Path("docs/closure-clusters.md")
GRADE = "ce46a95a324873a31be7bf2f07dd4f5651b181d12824f47be21ee032527294b5"
FIELDS = (
    "excluded_low",
    "excluded_high",
    "over_low",
    "over_high",
    "unblocked",
    "cut_avoided",
    "plain_low",
    "plain_high",
    "ease_low",
    "ease_high",
    "gather_low",
    "gather_high",
)


def vector(r):
    if not r["eligible"]:
        return [0] * len(FIELDS)
    arms = r["scores"]
    a, b = arms["predicted"], arms["equal"]
    if a["rejected"] or b["rejected"]:
        raise ValueError("Unexpected rejection")
    delta = r["pairs"]["equal"]
    return [
        *(delta[k][s] for k in ("excluded", "over") for s in ("low", "high")),
        int(a["excluded"] == 0) - int(b["excluded"] == 0),
        b["cut"] - a["cut"],
        *(r["family"][k]["excluded"][s] for k in src.FAMILIES for s in ("low", "high")),
    ]


def tables(rows):
    if len(rows) != 500:
        raise ValueError("Wrong denominator")
    results = []
    for key in KINDS:
        stats = cluster([r["keys"][key] for r in rows], [r["diff"] for r in rows])
        for field, st in zip(FIELDS, stats, strict=True):
            results.append({"key": key, "effect": field, **st})
    return {"image_closure_clusters.csv": results}


def run(root, paired, refs, published):
    old.private(root)
    d = root / src.STUDY
    idx = old.bind(d, GRADE)
    truth = old.cohort(paired, refs)
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "parent": GRADE,
        "refs": old.digest(refs),
        "paired": old.digest(paired / "paired.json"),
        "helpers": model.signature(
            ("audit_closure_support", "cluster_plan_rules", "stitch_topology")
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed study")
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            r = old.checked(d, idx, i)
            key = codes(json.loads(truth[i - 1]["geometry_text"]))
            rows.append(
                {
                    "rank": i,
                    "keys": key,
                    "diff": vector(r),
                    "input": idx[f"case_{i:03d}.json"],
                }
            )
        model.save(out, part, rows, published, tables(rows) if n == 500 else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "paired", "refs"):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
