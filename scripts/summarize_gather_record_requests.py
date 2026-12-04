"""Compare triggered record requests with equally many uniformly allocated requests."""

import argparse
from itertools import combinations
from math import comb
from pathlib import Path
from summarize_sleeve_material_repair import read, save


def summarize(rows, subset):
    n = len(rows)
    asked = [int(r["request"]) for r in rows]
    default = [int(r["absolute_joint"]) for r in rows]
    archived = [int(r["archive_joint"]) for r in rows]
    observed = sum(int(r["conditional_joint"]) for r in rows)
    gain = [b - a for a, b in zip(default, archived, strict=True)]
    total = sum(default)
    if observed != total + sum(d for d, a in zip(gain, asked, strict=True) if a):
        raise ValueError("Different conditional policy")
    k = sum(asked)
    correct_requests = sum(a and not d for a, d in zip(asked, default, strict=True))
    matched = [total + sum(sub) for sub in combinations(gain, k)]
    if len(matched) != comb(n, k):
        raise ValueError("Unexpected random allocation count")
    return {
        "subset": subset,
        "designs": n,
        "requested": k,
        "auto_executed": n - k,
        "auto_failures": n - total - correct_requests,
        "requests_on_bad": correct_requests,
        "requests_on_good": k - correct_requests,
        "always_absolute_joint": total,
        "always_archive_joint": sum(archived),
        "conditional_joint": observed,
        "uniform_mean_joint": sum(matched) / len(matched),
        "uniform_at_least_observed": sum(x >= observed for x in matched),
        "uniform_allocations": len(matched),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", choices=("development", "independent"))
    parser.add_argument("scores", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    rows = read(args.scores)
    ranks = {int(r["rank"]) for r in rows}
    expected = 16 if args.cohort == "development" else 9
    if (
        len(rows) != expected
        or len(ranks) != expected
        or (expected == 9 and ranks != set(range(1, 10)))
    ):
        raise ValueError("Incomplete frozen cohort")
    out = [summarize(rows, "all")]
    if args.cohort == "independent":
        out.append(summarize([r for r in rows if int(r["rank"]) != 1], "after_pilot"))
    save(args.summary, out)
