"""Pair both corruptions before summarizing the independent sleeve-record confirmation."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(rows):
    methods = defaultdict(dict)
    for r in rows:
        key = (int(r["rank"]), r["arm"])
        if key in methods[r["method"]]:
            raise ValueError("Duplicate receipt")
        methods[r["method"]][key] = r
    controls = methods.get("declared") or methods.get("source_flags")
    if not controls:
        raise ValueError("Missing declared or native-flag reference")
    ranks = sorted({n for n, arm in controls})
    expected = {(n, arm) for n in ranks for arm in ("plain", "full")}
    if ranks != list(range(1, len(ranks) + 1)):
        raise ValueError("Incomplete roster")
    result = []
    for method, pairs in methods.items():
        if set(pairs) != expected or any(
            pairs[k]["source"] != controls[k]["source"] for k in pairs
        ):
            raise ValueError("Unpaired sources")
        for group in ("all", "00", "01", "10", "11"):
            members = [
                n
                for n in ranks
                if group == "all" or pairs[n, "plain"]["source"] == group
            ]
            if not members:
                continue
            plain = [pairs[n, "plain"] for n in members]
            full = [pairs[n, "full"] for n in members]
            both = [
                int(a["joint"]) and int(b["joint"])
                for a, b in zip(plain, full, strict=True)
            ]
            errors = [float(r["repair_mm"]) for r in plain + full if r["repair_mm"]]
            bits = [int(r["record_bits"]) for r in plain if r["record_bits"]]
            result.append(
                dict(
                    method=method,
                    group=group,
                    designs=len(members),
                    plain_joint=sum(int(r["joint"]) for r in plain),
                    full_joint=sum(int(r["joint"]) for r in full),
                    both_joint=sum(both),
                    failed_ranks=" ".join(
                        str(n) for n, ok in zip(members, both, strict=True) if not ok
                    ),
                    unavailable_receipts=sum(
                        not int(r["receipt_available"]) for r in plain + full
                    ),
                    median_repair_mm=median(errors) if errors else None,
                    total_record_bits=sum(bits) if len(bits) == len(members) else None,
                )
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.scores.open(newline="") as f:
        rows = summarize(csv.DictReader(f))
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
