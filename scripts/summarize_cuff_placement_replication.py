"""Pair placement ablations at fixed cut width and aggregate by independent garment."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

ARMS = ("repeat", "fixed", "midpoint", "repair_anchor", "repair_gap")


def summarize(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    samples = defaultdict(dict)
    for r in rows:
        k = int(r["position"]), r["side"], float(r["change"])
        if r["arm"] in samples[k]:
            raise ValueError("Duplicate placement")
        samples[k][r["arm"]] = r
    ranks = (1, 3, 12, 16, 21, 32, 41, 93, 100, 101, 112, 122, 126)
    if set(samples) != set(product(ranks, ("left", "right"), (1.0, 0.9, 1.1))) or any(
        set(x) != set(ARMS) for x in samples.values()
    ):
        raise ValueError("Incomplete independent cohort")
    for group in samples.values():
        widths = [float(group[a]["width_mm"]) for a in ARMS[1:] if group[a]["width_mm"]]
        if widths and max(widths) - min(widths) > 1e-7:
            raise ValueError("Placement changed cut width")
    for phase in ("repair", "edit"):
        for arm in ARMS[1:]:
            for metric in (
                "width_error_mm",
                "upper_curve_mm",
                "lower_curve_mm",
                "center_mm",
                "centered_mm",
                "surface_mm",
            ):
                vals = defaultdict(list)
                scheduled = available = outside = 0
                for (pos, side, c), group in samples.items():
                    if (c == 1.0) != (phase == "repair"):
                        continue
                    scheduled += 1
                    if group["fixed"]["failure"] == "outside_native_range":
                        outside += 1
                        continue
                    if not all(
                        not group[n]["failure"] for n in ("repeat", "fixed", arm)
                    ):
                        continue
                    available += 1
                    raw, alt = group["fixed"][metric], group[arm][metric]
                    if raw and alt:
                        vals[pos].append((float(raw), float(alt)))
                ds = [mean(y - x for x, y in v) for v in vals.values()]
                lim = (None, None)
                if ds:
                    lim = np.quantile(
                        np.random.default_rng(20261201)
                        .choice(ds, (10000, len(ds)))
                        .mean(1),
                        [0.025, 0.975],
                    )
                yield {
                    "phase": phase,
                    "arm": arm,
                    "metric": metric,
                    "scheduled_wrists": scheduled,
                    "outside_range": outside,
                    "assembled_pair": available,
                    "paired_wrists": sum(map(len, vals.values())),
                    "designs": len(vals),
                    "fixed_mm": mean(mean(x for x, y in v) for v in vals.values())
                    if ds
                    else "",
                    "arm_mm": mean(mean(y for x, y in v) for v in vals.values())
                    if ds
                    else "",
                    "delta_mm": mean(ds) if ds else "",
                    "lo95_mm": lim[0],
                    "hi95_mm": lim[1],
                    "designs_improved": sum(x < -1e-6 for x in ds),
                    "designs_worsened": sum(x > 1e-6 for x in ds),
                }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = list(summarize(a.scores))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
