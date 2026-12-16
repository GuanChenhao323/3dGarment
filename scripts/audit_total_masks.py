"""Necessary conditions for arbitrary rewiring after a privileged count correction."""

import argparse
import json
import sys
from pathlib import Path

from check_plan_evidence import render
from compare_vertex_transfer import inputs
from draw_port_stream import checked
from grade_conditional_links import STRATA
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from stitch_topology import structure


def profile(graph):
    sizes, seams = graph
    masks = {p: [0] * n for p, n in sizes.items()}
    for a, b, _ in seams:
        for p, i in (a, b):
            if masks[p][i]:
                raise ValueError("Repeated endpoint")
            masks[p][i] = 1
    words = [tuple(v) for v in masks.values()]
    return {
        "panels": len(words),
        "degrees": sorted(map(sum, words)),
        "sizes": sorted((sum(v), len(v)) for v in words),
        "positions": sorted(min(v[i:] + v[:i] for i in range(len(v))) for v in words),
    }


def stages(data, target, score):
    a, b = profile(data), profile(target)
    observed = compare(data, target)
    if observed != {k: score[k] for k in observed} or not score["stitches"]:
        raise ValueError("Reference plan differs")
    out = {k: int(a[k] == b[k]) for k in a}
    out["exact"] = score["exact"]
    if list(out.values()) != sorted(out.values(), reverse=True):
        raise ValueError("Invalid hierarchy")
    return {**out, "incidence": score["incidence"], "oriented": score["oriented"]}


def run(root, paired, refs, first):
    private(root)
    g = root / "grade_total"
    m, ff = inputs(g, "all", "constrain_stitch_total")
    p, _ = inputs(root / "plans_degree", "all", "plan_mask_degrees")
    if (
        m["refs"] != digest(refs)
        or m["plans"] != digest(root / "plans_degree/all/done.json")
        or p["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Changed inputs")
    truth = cohort(paired, refs)
    rows = []
    for i in PILOT if first else range(1, 501):
        r = checked(g, ff, i)
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        data = shape(r["plan"]["actions"])
        scores = stages(data, target, r["results"]["reference"])
        rows.append((r["tags"], not r["results"]["joint"]["stitches"], scores))
    result = []
    for tag, n in STRATA.items():
        group = [(change, s) for tags, change, s in rows if tag in tags]
        if not first and len(group) != n:
            raise ValueError("Bad stratum")
        for k in ("corrected", "unchanged"):
            batch = [s for change, s in group if change == (k == "corrected")]
            if batch:
                result.append(
                    dict(
                        support=tag,
                        subset=k,
                        n=len(batch),
                        **{j: sum(s[j] for s in batch) for j in batch[0]},
                    )
                )
    return render(result)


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
        if raw != Path("reports/stitch_total_masks.csv").read_bytes():
            raise ValueError("Changed masks")
        print("verified reference mask summaries")
    else:
        sys.stdout.buffer.write(raw)
