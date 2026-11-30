"""Measure placement after legal cuff edits, weighting the registered garments equally."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(dict)
    for r in rows:
        case = r["position"], r["variant"], float(r["change"])
        subset = groups[r["cohort"]]
        if case in subset:
            raise ValueError("Duplicate cuff query")
        subset[case] = r
    for cohort, n in (("broad", 2), ("replication", 8), ("fresh", 9)):
        cases = groups[cohort]
        ids = {k[0] for k in cases}
        expected = {
            (i, v, c)
            for i in ids
            for v in ("low", "middle", "high")
            for c in (0.9, 0.95, 1.0)
        }
        if len(ids) != n or set(cases) != expected:
            raise ValueError("Incomplete registered cohort: " + cohort)
        for arm in ("frozen", "relative", "sleeve_gap"):
            for frame in ("mesh", "draft"):
                for part in ("whole", "band", "flounce", "sleeve", "other"):
                    col = f"{arm}_{frame}_{part}_mm"
                    ref = f"frozen_{frame}_{part}_mm"
                    identity = [float(r[col]) for k, r in cases.items() if k[2] == 1]
                    values = [float(r[col]) for k, r in cases.items() if k[2] < 1]
                    deltas = [
                        mean(
                            float(r[col]) - float(r[ref])
                            for k, r in cases.items()
                            if k[0] == i and k[2] < 1
                        )
                        for i in ids
                    ]
                    yield {
                        "cohort": cohort,
                        "arm": arm,
                        "frame": frame,
                        "region": part,
                        "designs": n,
                        "edits": len(values),
                        "max_identity_mm": max(identity),
                        "mean_edit_mm": mean(values),
                        "max_edit_mm": max(values),
                        "design_mean_improved": sum(v < -1e-6 for v in deltas),
                        "design_mean_worsened": sum(v > 1e-6 for v in deltas),
                    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scores", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    rows = list(summarize(args.scores))
    with args.out.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
