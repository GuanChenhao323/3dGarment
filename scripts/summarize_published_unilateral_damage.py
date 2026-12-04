"""Summarize source-directed repairs of singly corrupted, originally unilateral sleeves."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run(a):
    bank = {(int(r["rank"]), r["damage"], r["mask"]): r for r in read(a.bank)}
    cases = {(n, s) for n, s, _ in bank}
    if len(cases) != 32 or len(bank) != 4 * len(cases):
        raise ValueError("Expected four possible actions on 32 incoming cuts")
    groups = defaultdict(dict)
    for path in a.results:
        for row in read(path):
            n, side, m = int(row["rank"]), row["damaged_side"], row["method"]
            if (n, side) in groups[m]:
                raise ValueError("Duplicate output")
            original = bank[n, side, "00"]["source"]
            chosen = row["selected"]
            matched = bank.get((n, side, chosen), {})
            if original != row["source"] or int(row["joint"]) != int(
                matched.get("joint", 0)
            ):
                raise ValueError("Source or executable action changed")
            if int(row["correct"]) != int(original == chosen):
                raise ValueError("Mismatch in source decision")
            groups[m][n, side] = (original, chosen, int(row["joint"]))
    out = []
    for m, group in sorted(groups.items()):
        if set(group) != cases:
            raise ValueError("Missing registered incoming cut")
        buckets = defaultdict(list)
        for (n, s), (src, chosen, joint) in group.items():
            index = ("left", "right").index(s)
            operation = (
                "removed_original_gather"
                if src[index] == "1"
                else "introduced_extra_gather"
            )
            for scope in (
                "all",
                operation,
                "source_" + ("right" if src == "01" else "left"),
            ):
                buckets[scope].append((n, src, chosen, joint))
        for scope, rows in sorted(buckets.items()):
            by_design = defaultdict(list)
            for n, _, _, v in rows:
                by_design[n].append(v)
            out.append(
                {
                    "method": m,
                    "subset": scope,
                    "designs": len(by_design),
                    "receipts": len(rows),
                    "both_classes_correct": sum(o == v for _, o, v, _ in rows),
                    "abstained": sum(not v for _, _, v, _ in rows),
                    "joint": sum(j for *_, j in rows),
                    "all_cases_per_design": sum(all(v) for v in by_design.values()),
                }
            )
    with a.summary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out[0])
        writer.writeheader()
        writer.writerows(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("summary", type=Path)
    p.add_argument("results", nargs="+", type=Path)
    run(p.parse_args())
