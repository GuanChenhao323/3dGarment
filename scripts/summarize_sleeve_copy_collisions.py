"""Summarize checksum variation using one complete group of interventions per seed."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        key = int(row["bits_per_side"]), int(row["seed"])
        case = int(row["rank"]), row["arm"]
        if case in groups[key]:
            raise ValueError("Duplicate receipt")
        groups[key][case] = row
    if set(groups) != {(width, seed) for width in (4, 8) for seed in range(-1, 64)}:
        raise ValueError("Incomplete seed schedule")
    reference = groups[4, -1]
    if len(reference) != 45 or len({rank for rank, _ in reference}) != 9:
        raise ValueError("Unexpected intervention count")
    results = []
    for (width, seed), cases in sorted(groups.items()):
        if cases.keys() != reference.keys():
            raise ValueError("Different cases")
        nfalse = nfailed = erased = near = 0
        for key, row in cases.items():
            if any(
                row[f] != reference[key][f]
                for f in ("changed", "exact_joint", "keep_receipt_joint")
            ):
                raise ValueError("Different native endpoint")
            alias = int(row["false_copy"])
            if row["joint"] != row["keep_receipt_joint" if alias else "exact_joint"]:
                raise ValueError("Score differs from native endpoint")
            nfalse += alias
            nfailed += 1 - int(row["joint"])
            erased += alias * int(key[1].endswith("_erased"))
            near += alias * int(key[1].endswith("_within_bin"))
        results.append(
            {
                "bits_per_side": width,
                "seed": seed,
                "designs": 9,
                "receipts": len(cases),
                "false_copy": nfalse,
                "false_erased": erased,
                "false_near": near,
                "failed": nfailed,
            }
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.source.open(newline="") as stream:
        results = summarize(csv.DictReader(stream))
    with a.out.open("w", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
