"""Report source-length interventions at both drafting tolerances, retaining both damaged sides."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def run(a):
    groups = defaultdict(dict)
    with a.scores.open(newline="") as f:
        for r in csv.DictReader(f):
            key = (int(r["rank"]), r["enrollment"], r["plain_side"])
            g = groups[float(r["tolerance"]), r["method"]]
            if key in g or int(r["repair"]) * int(r["edit"]) != int(r["joint"]):
                raise ValueError("Duplicate or inconsistent outcome")
            g[key] = r
    out = []
    expected = groups[0.0001, "midpoint"].keys()
    if len(expected) != 42 or len(groups) != 8:
        raise ValueError("Incomplete 21-design, two-orientation study")
    for (t, m), g in sorted(groups.items()):
        if g.keys() != expected:
            raise ValueError("Different cases")
        base = groups[t, "midpoint"]
        out.append(
            {
                "tolerance": t,
                "method": m,
                "receipts": len(g),
                "asked": sum(int(r["extra_bits"]) > 0 for r in g.values()),
                "bits": sum(int(r["extra_bits"]) for r in g.values()),
                "repair": sum(int(r["repair"]) for r in g.values()),
                "edit": sum(int(r["edit"]) for r in g.values()),
                "joint": sum(int(r["joint"]) for r in g.values()),
                "rescued": sum(g[k]["joint"] > base[k]["joint"] for k in expected),
                "lost": sum(g[k]["joint"] < base[k]["joint"] for k in expected),
                "max_sleeve_mm": max(float(r["repair_sleeve_mm"]) for r in g.values()),
            }
        )
    with a.summary.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=out[0])
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("summary", type=Path)
    run(p.parse_args())
