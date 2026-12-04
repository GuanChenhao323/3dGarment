"""Compare material-area rankings and necessary stretch cutoffs at the design level."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run(a):
    valid = {int(r["rank"]) for r in read(a.contacts) if r["valid"] == "1"}
    candidates = defaultdict(dict)
    for r in read(a.candidates):
        costs = candidates[int(r["rank"]), r["damage"], r["observation"]]
        if r["mask"] in costs:
            raise ValueError("Duplicate candidate")
        costs[r["mask"]] = float(r["lower_k"])
    groups = defaultdict(list)
    cutoffs = defaultdict(list)
    for r in read(a.grades):
        rank, side = int(r["rank"]), r["damaged_side"]
        _, obs, prior = r["method"].split("_")
        relevant = ("01", "10") if prior == "one" else ("00", "01", "10", "11")
        costs = candidates[rank, side, obs]
        ordered = sorted(relevant, key=costs.get)
        first, second = ordered[:2]
        choice = first if costs[second] - costs[first] > 1e-12 else ""
        if (
            len(costs) != 4
            or choice != r["selected"]
            or int(choice == r["source"]) != int(r["correct"])
        ):
            raise ValueError("Inconsistent area ranking")
        for cohort in ("all", "collision_free") if rank in valid else ("all",):
            key = cohort, r["method"]
            stability = costs[second] / costs[first] - 1
            groups[key].append({**r, "stability": stability})
            for limit in (1.01, 1.03, 1.05, 1.10):
                masks = {m for m in relevant if costs[m] <= limit}
                cutoffs[cohort, r["method"], limit].append(
                    (len(masks), r["source"] in masks)
                )
    summary = []
    for (cohort, m), rows in sorted(groups.items()):
        by = defaultdict(dict)
        for r in rows:
            scores = by[r["rank"]]
            if r["damaged_side"] in scores:
                raise ValueError("Duplicate case")
            scores[r["damaged_side"]] = int(r["joint"])
        if any(set(pair) != {"left", "right"} for pair in by.values()):
            raise ValueError("Incomplete design")
        summary.append(
            {
                "cohort": cohort,
                "method": m,
                "designs": len(by),
                "receipts": len(rows),
                "correct": sum(int(r["correct"]) for r in rows),
                "joint": sum(sum(p.values()) for p in by.values()),
                "both_orientations": sum(all(p.values()) for p in by.values()),
                **{
                    f"correct_stable_{pct}pct": sum(
                        int(r["correct"]) and r["stability"] > pct / 100 + 1e-12
                        for r in rows
                    )
                    for pct in (1, 5, 10)
                },
                **{
                    f"wrong_stable_{pct}pct": sum(
                        bool(r["selected"])
                        and not int(r["correct"])
                        and r["stability"] > pct / 100 + 1e-12
                        for r in rows
                    )
                    for pct in (1, 5, 10)
                },
                "abstained": sum(not r["selected"] for r in rows),
            }
        )
    bounds = []
    for (c, m, limit), v in sorted(cutoffs.items()):
        bounds.append(
            {
                "cohort": c,
                "method": m,
                "limit": limit,
                "receipts": len(v),
                "empty": sum(n == 0 for n, _ in v),
                "multiple": sum(n > 1 for n, _ in v),
                "source_retained": sum(t for _, t in v),
                "source_ruled_out": sum(not t for _, t in v),
                "unique_correct": sum(n == 1 and t for n, t in v),
                "unique_wrong": sum(n == 1 and not t for n, t in v),
            }
        )
    save(a.summary, summary)
    save(a.bounds, bounds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("grades", "candidates", "contacts", "summary", "bounds"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
