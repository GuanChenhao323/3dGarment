"""Reproduce support, complexity and overlap statistics using only count tables."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def counts(path, n):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if [int(r["rank"]) for r in rows] != list(range(1, n + 1)):
        raise ValueError("Changed rank sequence")
    return [{k: int(v) if v.isdigit() else v for k, v in r.items()} for r in rows]


def overlap(rows, fields):
    """Estimate both proportions on the covariate distribution of supported unseen designs."""
    cells = defaultdict(lambda: [[], []])
    for row in rows:
        cells[tuple(row[k] for k in fields)][row["seen"]].append(row)
    both = [g for g in cells.values() if all(g)]
    if not both:
        return {"n_unseen": 0}
    n = sum(len(x) for x, _ in both)
    rates = {}
    for k in ("same_exact", "t2", "joint"):
        x = sum(sum(r[k] for r in a) for a, b in both) / n
        y = sum(len(a) * sum(r[k] for r in b) / len(b) for a, b in both) / n
        rates[k] = {"unseen": x, "seen_standardized": y, "difference": x - y}
    return {
        "strata": len(both),
        "n_unseen": n,
        "n_seen": sum(len(y) for _, y in both),
        **rates,
    }


def check_group(x):
    flags = (x["panels"], x["runs"], x["exact"])
    expected = {
        (0, 0, 0): "new_panels",
        (1, 0, 0): "new_runs",
        (1, 1, 0): "new_exact",
        (1, 1, 1): "seen",
    }
    if expected.get(flags) != x["group"]:
        raise ValueError("Bad support label")


def summarize(folder):
    cohort = counts(folder / "generated_novelty_453.csv", 453)
    size = counts(folder / "generated_size_453.csv", 453)
    geo = counts(folder / "generated_correspondence_453.csv", 453)
    topo = counts(folder / "generated_topology_453.csv", 453)
    val = counts(folder / "stitch_validation_support_500.csv", 500)
    for x in val:
        check_group(x)
    rows = []
    for x, c, b, t in zip(cohort, size, geo, topo, strict=True):
        check_group(x)
        if x["status"] != b["status"] or t["status"] != x["status"]:
            raise ValueError("Different statuses")
        if x["status"] == "ok":
            if (x["same_exact"], x["complete"], x["t2"], c["seams"]) != (
                t["same_flip"],
                t["primary_complete"],
                b["base_t2"],
                b["n_gt"],
            ):
                raise ValueError("Existing independent scores changed")
        elif x["complete"] or x["t2"]:
            raise ValueError("Failure scored as success")
        if (
            not (x["same_exact"] <= x["same_runs"] <= x["same_panels"] <= x["valid"])
            or x["joint"] != x["same_exact"] * x["complete"] * x["t2"]
        ):
            raise ValueError("Invalid nested endpoint")
        rows.append({**x, **c, "seen": x["exact"]})

    def stats(g):
        return {
            "n": len(g),
            **{
                k: sum(r[k] for r in g)
                for k in (
                    "same_panels",
                    "same_runs",
                    "same_exact",
                    "t2",
                    "complete",
                    "joint",
                    "valid",
                    "pred_seen_panels",
                    "back",
                )
            },
            "medians": {
                k: float(np.median([r[k] for r in g]))
                for k in ("panels", "seams", "edges", "self_seams", "curved")
            },
        }

    return {
        "validation": dict(Counter(x["group"] for x in val)),
        "archive": {
            label: stats(
                [
                    x
                    for x in rows
                    if (not x["seen"] if label == "unseen" else x["group"] == label)
                ]
            )
            for label in ("seen", "unseen", "new_panels", "new_runs", "new_exact")
        },
        "overlap": {
            "+".join(keys): overlap(rows, keys)
            for keys in (
                ("panels", "seams"),
                ("panels", "seams", "back"),
                ("panels", "seams", "back", "edges"),
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    print(json.dumps(summarize(p.parse_args().reports), indent=2))
