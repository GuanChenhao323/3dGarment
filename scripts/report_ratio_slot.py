"""Report the first alternative as a fixed rule, without hindsight selection."""

import argparse
import csv
import sys
from pathlib import Path

from compare_vertex_transfer import inputs
from draw_port_stream import checked


def summarize(rows, method):
    totals = {"support": "total", "method": method, "n": len(rows), "active": 0}
    for key in ("verified", "joint_possible", "over", "own_bad", "hits"):
        for col in ("base", "second", "more", "less"):
            totals[key + "_" + col] = 0
    for r in rows:
        ids = r["plans"][method]
        totals["active"] += int(len(ids) > 1)
        a = r["scores"][ids[0]]
        b = r["scores"][ids[1]] if len(ids) > 1 else a
        for key in ("verified", "joint_possible", "over", "own_bad", "hits"):
            totals[key + "_base"] += a[key]
            totals[key + "_second"] += b[key]
            totals[key + "_more"] += int(b[key] > a[key])
            totals[key + "_less"] += int(b[key] < a[key])
    return totals


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("grade", type=Path)
    root = ap.parse_args().grade
    _, f = inputs(root, "all", "grade_ratio_sets")
    rows = [checked(root, f, i) for i in range(1, 501)]
    table = [summarize(rows, m) for m in ("independent", "linked")]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
