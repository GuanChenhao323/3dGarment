"""Evaluate frozen receipt-specific source-record priorities using executed native edits."""

import argparse
import csv
from math import comb
from pathlib import Path

from summarize_mixed_export_edits import read

ARMS = ("plain", "both_1.50")


def index(rows, method=None):
    result = {}
    for row in rows:
        if method and row["method"] != method:
            continue
        key = int(row["rank"]), row["arm"]
        if key in result:
            raise ValueError(f"Duplicate receipt {key}")
        result[key] = row
    return result


def missing_first_gain(missing, gains, budget):
    """Expected gain when uniform selection first exhausts technical abstentions."""
    improvement = 0.0
    for unavailable in (True, False):
        group = [g for g, m in zip(gains, missing, strict=True) if m == unavailable]
        if group:
            take = min(len(group), budget)
            improvement += take * sum(group) / len(group)
            budget -= take
    return improvement


def evaluate(priorities, likelihood, queries):
    ranks = sorted({n for n, _ in priorities})
    keys = {(n, arm) for n in ranks for arm in ARMS}
    if not ranks or any(set(d) != keys for d in (priorities, likelihood, queries)):
        raise ValueError("Incomplete rankings or native outcomes")
    if any(likelihood[k]["source_mask"] != queries[k]["source_mask"] for k in keys):
        raise ValueError("Unmatched source garment")
    if any(int(queries[k]["query"]) != 1 for k in keys):
        raise ValueError("Missing executed source consultation")
    methods = {
        "class": ("missing", "class_risk"),
        "request": ("missing", "request_risk", "mean_mm"),
    }
    total = len(ranks)
    for k in (0, total // 4, total // 2, total):
        for method in methods if 0 < k < total else ["all" if k else "none"]:
            result = {}
            accepted = {}
            for arm in ARMS:
                # Enrollment rank gives deterministic priority to the earlier garment on a tie.
                fields = methods.get(method, ())
                order = sorted(
                    ranks,
                    key=lambda n: (
                        *(-float(priorities[n, arm][field]) for field in fields),
                        n,
                    ),
                )
                asked = set(order[:k])
                base = {n: int(likelihood[n, arm]["joint"]) for n in ranks}
                source = {n: int(queries[n, arm]["joint"]) for n in ranks}
                accepted[arm] = {
                    n for n in ranks if (source[n] if n in asked else base[n])
                }
                gains = [source[n] - base[n] for n in ranks]
                available = gains.count(1)
                hits = sum(source[n] > base[n] for n in asked)
                # When every query preserves previous successes this is the exact
                # single-arm upper tail under sampling k garments without replacement.
                tail = None
                if -1 not in gains:
                    tail = sum(
                        comb(available, j) * comb(total - available, k - j)
                        for j in range(hits, min(available, k) + 1)
                        if 0 <= k - j <= total - available
                    ) / comb(total, k)
                # Condition on observed packet sizes only for retrospective comparison.
                # The ranking itself has no access to the source packet.
                size_groups = {}
                for n in ranks:
                    size_groups.setdefault(int(queries[n, arm]["bytes"]), set()).add(n)
                matched_bytes = sum(
                    len(asked & group)
                    * sum(source[n] - base[n] for n in group)
                    / len(group)
                    for group in size_groups.values()
                )
                result[arm] = dict(
                    method=method,
                    arm=arm,
                    n=total,
                    queries=k,
                    ranks=" ".join(map(str, order[:k])),
                    bytes=sum(int(queries[n, arm]["bytes"]) for n in asked),
                    successes=len(accepted[arm]),
                    corrected=hits,
                    harmed=sum(source[n] < base[n] for n in asked),
                    missed_failures=sum(not base[n] for n in set(ranks) - asked),
                    uniform_expected=sum(base.values()) + k / total * sum(gains),
                    missing_first_expected=sum(base.values())
                    + missing_first_gain(
                        [bool(int(priorities[n, arm]["missing"])) for n in ranks],
                        gains,
                        k,
                    ),
                    matched_packet_sizes_expected=sum(base.values()) + matched_bytes,
                    best_possible=sum(base.values())
                    + sum(sorted(gains, reverse=True)[:k]),
                    descriptive_uniform_tail=tail,
                )
            for arm in ARMS:
                yield dict(
                    **result[arm],
                    both_receipts=len(accepted[ARMS[0]] & accepted[ARMS[1]]),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("priorities", "likelihood", "queries", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    results = list(
        evaluate(
            index(read(a.priorities)),
            index(read(a.likelihood), "by_role"),
            index(read(a.queries), "always"),
        )
    )
    with a.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
