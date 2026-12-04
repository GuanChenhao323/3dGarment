"""Summarize matched repairs with and without an archived fullness measurement."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

from summarize_sleeve_material_repair import read, save


def run(a):
    groups = defaultdict(list)
    keys = set()
    for r in read(a.scores):
        key = r["rank"], r["damage"], r["method"]
        if key in keys or int(r["joint"]) != int(r["repair"]) * int(r["edit"]):
            raise ValueError("Duplicate or inconsistent source action")
        keys.add(key)
        groups["all", r["method"]].append(r)
        groups["deleted" if r["removed"] == "1" else "added", r["method"]].append(r)
    if len({len(v) for (c, _), v in groups.items() if c == "all"}) != 1:
        raise ValueError("Unequal policy coverage")
    out = []
    for (subset, method), rows in sorted(groups.items()):
        designs = defaultdict(list)
        for r in rows:
            designs[r["rank"]].append(r["joint"] == "1")
        if any(len(x) != (2 if subset == "all" else 1) for x in designs.values()):
            raise ValueError("Missing damage orientation")
        contour = [float(r["repair_mm"]) for r in rows if r["repair_mm"]]
        out.append(
            {
                "subset": subset,
                "method": method,
                "designs": len(designs),
                "receipts": len(rows),
                "repair": sum(int(r["repair"]) for r in rows),
                "edit": sum(int(r["edit"]) for r in rows),
                "joint": sum(int(r["joint"]) for r in rows),
                "all_per_design": sum(all(v) for v in designs.values()),
                "median_absolute_q_error": median(
                    abs(float(r["q"]) - float(r["declared_q"])) for r in rows
                ),
                "scored_contours": len(contour),
                "median_repair_mm": median(contour) if contour else None,
            }
        )
    save(a.summary, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("summary", type=Path)
    run(p.parse_args())
