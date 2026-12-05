"""Exact effect of roster order on the total byte cost of the fixed sleeve protocol."""

import argparse
import csv
from collections import Counter
from functools import cache
from math import comb
from pathlib import Path


def byte_width(bits):
    return (bits + 7) // 8


def order_counts(plain, unilateral, bilateral, batch):
    """Count distinct state orders by total (interactive minus direct) before replies."""
    if min(plain, unilateral, bilateral) < 0 or batch < 1:
        raise ValueError("Invalid roster or group size")

    @cache
    def solve(p, u, b):
        size = min(batch, p + u + b)
        if not size:
            return {0: 1}
        result = Counter()
        for i in range(max(0, size - u - b), min(p, size) + 1):
            for j in range(max(0, size - i - u), min(b, size - i) + 1):
                k = size - i - j
                ways = comb(size, i) * comb(size - i, j)
                first = 2 * i + 8 * k + 9 * j
                direct = first + 7 * j
                delta = byte_width(first) + byte_width(j) - byte_width(direct)
                for rest, count in solve(p - i, u - k, b - j).items():
                    result[delta + rest] += ways * count
        return dict(result)

    result = solve(plain, unilateral, bilateral)
    n = plain + unilateral + bilateral
    if sum(result.values()) != comb(n, plain) * comb(n - plain, bilateral):
        raise ValueError("State orders did not reconstruct the full sample space")
    return result


def rows(framing, screen):
    with framing.open(newline="") as f:
        costs = [r for r in csv.DictReader(f) if r["method"] == "fixed"]
    with screen.open(newline="") as f:
        screened = list(csv.DictReader(f))
    result = []
    for row in costs:
        arm = row["arm"]
        unilateral = [r for r in screened if r["arm"] == arm]
        if len({r["rank"] for r in unilateral}) != len(unilateral) or any(
            r["source_mask"] not in ("01", "10") for r in unilateral
        ):
            raise ValueError("Unexpected unilateral ledger")
        n = int(row["designs"])
        b = int(row["byte_aligned_direct"]) - n
        u = len(unilateral)
        size = int(row["group_size"])
        distribution = order_counts(n - b - u, u, b, size)
        replies = int(row["reply"])
        delta = {d + replies: count for d, count in distribution.items()}
        observed = int(row["interactive"]) - int(row["direct"])
        if observed not in delta:
            raise ValueError("Measured wire length outside exact permutation support")
        total = sum(delta.values())
        result.append(
            {
                "method": "fixed",
                "arm": arm,
                "designs": n,
                "group_size": size,
                "plain": n - b - u,
                "unilateral": u,
                "bilateral": b,
                "reply_bytes": replies,
                "observed_delta": observed,
                "mean_delta": sum(d * c for d, c in delta.items()) / total,
                "min_delta": min(delta),
                "max_delta": max(delta),
                "smaller": sum(c for d, c in delta.items() if d < 0) / total,
                "equal": delta.get(0, 0) / total,
                "larger": sum(c for d, c in delta.items() if d > 0) / total,
            }
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("framing", "screen", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = rows(args.framing, args.screen)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
