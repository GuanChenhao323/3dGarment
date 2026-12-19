"""Check whether the same drawings account for paired changes in both numerical arms."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked
from predict_stitch_program import digest

GRADE = "277515d31888ebb31cd75fdd0603e56b644077ebd8abeee0d9de5a5cbefbca00"


def comparisons(rows, metric, sign):
    def selected(suffix):
        return {
            r["rank"]
            for r in rows
            if r["scores"]["emitted" + suffix][metric]
            - r["scores"]["procedure" + suffix][metric]
            == sign
        }

    f = selected("_frequency")
    c = selected("_contour")
    old = selected("")
    common = f & c
    counts = Counter(r["key"] for r in rows if r["key"])
    shared = [r for r in rows if r["rank"] in common]
    return {
        "metric": metric,
        "sign": sign,
        "frequency": len(f),
        "contour": len(c),
        "original": len(old),
        "union": len(f | c),
        "common": len(common),
        "also_original": len(common & old),
        "keys": len({r["key"] for r in shared}),
        "repeated": sum(counts[r["key"]] > 1 for r in shared),
    }


def run(root):
    folder = root / "grade"
    if digest(folder / "all/done.json") != GRADE:
        raise ValueError("Unexpected grade")
    _, ix = inputs(folder, "all", "grade_contour_amounts")
    rows = [checked(folder, ix, i) for i in range(1, 501)]
    results = [
        comparisons(rows, m, s)
        for m in ("full_rule", "verified", "joint", "t2", "t1_fail")
        for s in (1, -1)
    ]
    out = csv.DictWriter(sys.stdout, fieldnames=list(results[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
