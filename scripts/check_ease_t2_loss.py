"""Reconstruct the lost T2 check on each reader's own pre-solve correspondence."""

import sys
from collections import Counter
from pathlib import Path

from free_boundary_lengths import restore
from grade_stitch_vertex import as_trace
from predict_stitch_program import read
from run_free_boundary import mapping_of
from score_coupled_images import cohort
from score_rule_recovery import materialize
from score_stitch_program import checked, parse_output

from sewable.gen.stitch_program import compact


def check(paired, refs, results, outputs, *roots):
    freq = Counter()
    ranks = set()
    co = cohort(paired, refs)
    for f in results.glob("case_*.json"):
        row = read(f)
        for m, r in row["scores"].items():
            if r["execute"]["t2"] >= r["attach"]["t2"]:
                continue
            ranks.add(row["rank"])
            a, t = materialize(*(read(root / f.name) for root in roots))
            p = parse_output(compact(a[m]["drawing"]["geometry"]), "geometry")[0]
            _, _, g = mapping_of(p, co[row["rank"] - 1], as_trace(t[m]))
            q = restore(p, **read(outputs / f.name)["entries"][m]["solution"]["step"])
            rep, _, _ = checked(q, g)
            for x in rep["items"]:
                if x["level"] == "T2" and x["status"] == "fail":
                    item = x["ids"]
                    j = item["stitch"]
                    source = t[m]["correspondence"][j]["source"]
                    freq[m, x["check"], source] += 1
    if len(ranks) != 1 or freq != Counter(
        {
            (m, "seam_length", "unmatched"): 2
            for m in ("separate", "backoff", "coupled", "measured")
        }
    ):
        raise ValueError(f"Different T2 loss: {freq}")
    print("One shared T2 loss with two unmatched default checks per reader")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
