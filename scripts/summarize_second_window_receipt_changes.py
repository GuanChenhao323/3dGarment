"""Measure side-specific sensitivity to the two receipt geometries with an unchanged rendering."""

import argparse
import csv
from collections import Counter
from pathlib import Path


def summarize(rows):
    by_key = {}
    for r in rows:
        key = (r["method"], int(r["rank"]), r["arm"])
        if key in by_key:
            raise ValueError("Duplicate prediction")
        by_key[key] = r
    methods = ("frozen", "fine_ruler", "ruler_3mm")
    if set(by_key) != {
        (m, n, arm)
        for m in methods
        for n in range(1, 19)
        for arm in ("original", "plain", "full")
    }:
        raise ValueError("Expected three reads of all eighteen designs")
    detail = []
    summary = []
    for m in methods:
        counts = Counter()
        for n in range(1, 19):
            orig, plain, full = [
                by_key[m, n, arm] for arm in ("original", "plain", "full")
            ]
            truth = orig["source"]
            if plain["source"] != truth or full["source"] != truth or len(truth) != 2:
                raise ValueError("Changed paired source")
            asked = 0
            final = ""
            for side, s in enumerate(truth):
                a, b = plain["selected"][side], full["selected"][side]
                if "?" in (a, b):
                    state = "incomplete"
                elif a == b:
                    state = "stable_correct" if a == s else "stable_wrong"
                else:
                    state = (
                        "follows_receipt" if (a, b) == ("0", "1") else "opposes_receipt"
                    )
                query = a != b or "?" in (a, b)
                decided = s if query else a
                final += decided
                asked += query
                counts[state] += 1
                detail.append(
                    dict(
                        method=m,
                        rank=n,
                        side=("left", "right")[side],
                        source=s,
                        original=orig["selected"][side],
                        plain=a,
                        full=b,
                        state=state,
                        query=int(query),
                        after_query=decided,
                    )
                )
            counts["queried_designs"] += asked > 0
            counts["query_bits"] += asked
            counts["correct_after_query"] += final == truth
            counts["correct_both_receipts"] += (
                plain["selected"] == full["selected"] == truth
            )
        summary.append(
            dict(
                method=m,
                designs=18,
                sleeves=36,
                **{
                    k: counts[k]
                    for k in (
                        "stable_correct",
                        "stable_wrong",
                        "follows_receipt",
                        "opposes_receipt",
                        "incomplete",
                        "correct_both_receipts",
                        "queried_designs",
                        "query_bits",
                        "correct_after_query",
                    )
                },
            )
        )
    return detail, summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("detail", type=Path)
    p.add_argument("summary", type=Path)
    a = p.parse_args()
    with a.scores.open(newline="") as f:
        outputs = summarize(csv.DictReader(f))
    for path, rows in zip((a.detail, a.summary), outputs, strict=True):
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
