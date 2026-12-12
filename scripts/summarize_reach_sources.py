"""Reconcile archived generation errors with flag and target-length sensitivity strata."""

import csv
from collections import Counter
from pathlib import Path


def summarize(folder):
    def read(key):
        with (folder / f"generated_{key}_453.csv").open(encoding="utf8") as f:
            return list(csv.DictReader(f))

    groups = ("flagged", "outside", "within")
    totals = Counter()
    for i, (r, a, b) in enumerate(
        zip(read("reach_sources"), read("reach"), read("novelty"), strict=True), 1
    ):
        if any(int(t["rank"]) != i or t["status"] != r["status"] for t in (r, a, b)):
            raise ValueError("Wrong source cohort")
        v = {k: int(x) for k, x in r.items() if k not in ("status", "rank")}
        for g in groups:
            if not (
                0
                <= v[g + "_impossible"]
                <= v[g + "_failed"]
                <= v[g + "_over"]
                <= v[g + "_matched"]
            ):
                raise ValueError("Impossible transition")
        for k in ("matched", "over", "failed", "impossible"):
            if sum(v[g + "_" + k] for g in groups) != int(a[k]):
                raise ValueError("Missing matched seam")
        totals.update(v)
        totals["enrolled"] += 1
        totals["within_fail_designs"] += bool(v["within_failed"])
        totals["within_blocked_designs"] += bool(v["within_impossible"])
        if int(a["complete"]) and int(b["same_exact"]):
            totals["eligible"] += 1
            totals["eligible_within_blocked"] += bool(v["within_impossible"])
            if v["within_matched"] == int(a["matched"]):
                totals["all_within_eligible"] += 1
                totals["all_within_fail"] += bool(int(a["failed"]))
                totals["all_within_blocked"] += bool(int(a["impossible"]))
    if totals["enrolled"] != 453:
        raise ValueError("Incomplete archive")
    return dict(totals)


if __name__ == "__main__":
    print(summarize(Path(__file__).resolve().parents[1] / "reports"))
