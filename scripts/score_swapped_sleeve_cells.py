"""Score useful repairs and intact-paper damage under mismatched three-bit records."""

import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path


def unpack(path, size):
    groups = defaultdict(dict)
    symbols = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            gid = (r["block"], int(r["rank"]))
            sym, borrowed = int(r["symbol"]), int(r["borrowed"])
            if sym != symbols.setdefault(gid, sym) or not 0 <= sym < 8:
                raise ValueError("Changed stored symbol")
            key = (r["view"], borrowed)
            if key in groups[gid]:
                raise ValueError("Duplicate cut")
            groups[gid][key] = (int(r["kept"]), int(r["joint"]))
    if len(groups) != size:
        raise ValueError("Unexpected cohort size")
    scores = {}
    for gid, out in groups.items():
        intact = (
            ("archived", "redraft")
            if ("archived", 0) in out
            else ("released", "native_intact")
        )
        damaged = (
            ("received", "equalized")
            if ("received", 0) in out
            else ("excess", "equalized")
        )
        if len(out) != 32 or any(out[v, symbols[gid]][0] != 1 for v in intact):
            raise ValueError(
                "Expected four receipts and actual retention of both intact papers"
            )
        for b in range(8):
            scores[gid, b] = (
                int(all(out[v, b][1] for v in intact + damaged)),
                sum(1 - out[v, b][0] for v in intact),
                sum(out[v, symbols[gid]][1] and not out[v, b][1] for v in intact),
                sum(out[v, b][1] for v in damaged),
            )
    return symbols, scores


def summarize(dev, test):
    cases = [unpack(dev, 43), unpack(test, 24)]
    symbols, scores = cases[0]
    universal = max(range(8), key=lambda b: sum(scores[g, b][0] for g in symbols))
    rows = []
    for name, (s, points) in zip(("validation", "official"), cases, strict=True):
        n = len(s)
        counts = Counter(s.values())
        for method in ("matched", "other_design", "fixed_from_validation"):
            totals = [Fraction(0) for _ in range(4)]
            for g, own in s.items():
                for b in range(8):
                    weight = (
                        Fraction(counts[b] - int(b == own), n - 1)
                        if method == "other_design"
                        else int(b == (own if method == "matched" else universal))
                    )
                    for j, val in enumerate(points[g, b]):
                        totals[j] += weight * val
            rows.append(
                dict(
                    zip(
                        (
                            "all_four",
                            "intact_modified",
                            "intact_pass_lost",
                            "damaged_joint",
                        ),
                        map(float, totals),
                        strict=True,
                    ),
                    cohort=name,
                    designs=n,
                    method=method,
                    fixed_code=universal if method == "fixed_from_validation" else "",
                )
            )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "official", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    rows = summarize(a.validation, a.official)
    with a.out.open("x", newline="") as output:
        writer = csv.DictWriter(output, rows[0])
        writer.writeheader()
        writer.writerows(rows)
