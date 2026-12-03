"""Choose one scalar cutoff on development source papers and test it on a disjoint roster."""

import argparse
import csv
import math
from itertools import pairwise, product
from pathlib import Path


def readrows(p):
    with p.open(newline="") as f:
        r = list(csv.DictReader(f))
    keys = {(int(x["rank"]), x["source"], x["measure"], x["round_mm"]) for x in r}
    ids = {k[0] for k in keys}
    if (
        not ids
        or keys
        != set(
            product(
                ids,
                ("plain", "gather", "released_gather"),
                ("primary", "full"),
                ("0.0", "0.1", "1.0"),
            )
        )
        or len(keys) != len(r)
    ):
        raise ValueError("Missing or duplicate readings")
    for row in r:
        step = float(row["round_mm"])
        if step:
            value = float(row["mean_excess_mm"])
            tick_value = round(4 * value / step) * step / 4
            if abs(tick_value - value) > 1e-9:
                raise ValueError("Rounded four-panel reading falls outside the tick grid")
            row["mean_excess_mm"] = str(tick_value)
    return r


def threshold(a):
    values = sorted({float(x["mean_excess_mm"]) for x in a})
    candidates = [
        math.nextafter(values[0], -math.inf),
        *[(x + y) / 2 for x, y in pairwise(values)],
        values[-1],
    ]

    def correct(t):
        return sum(
            (float(x["mean_excess_mm"]) > t) == bool(int(x["gather"])) for x in a
        )

    scores = [correct(t) for t in candidates]
    best = max(scores)
    ties = [t for t, c in zip(candidates, scores, strict=True) if c == best]
    return ties[(len(ties) - 1) // 2]


def run(a):
    dev, test = readrows(a.dev), readrows(a.test)
    results = []
    for kind, step in product(("primary", "full"), ("0.0", "0.1", "1.0")):

        def select(data, kind=kind, step=step):
            return [x for x in data if x["measure"] == kind and x["round_mm"] == step]

        train = [x for x in select(dev) if x["source"] != "released_gather"]
        for policy, t in [
            ("fixed_half", 0.5),
            ("fixed_fine", 0.05),
            ("development", threshold(train)),
        ]:
            group = select(test)
            for h in ("plain", "gather", "released_gather"):
                rows = [x for x in group if x["source"] == h]
                errors = [
                    x["rank"]
                    for x in rows
                    if (float(x["mean_excess_mm"]) > t) != bool(int(x["gather"]))
                ]
                results.append(
                    {
                        "measure": kind,
                        "round_mm": step,
                        "policy": policy,
                        "threshold_mm": t,
                        "source": h,
                        "count": len(rows),
                        "correct": len(rows) - len(errors),
                        "error_ranks": " ".join(errors),
                    }
                )
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dev", "test", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
