"""Score both design histories per independent garment, including errors in each direction."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def read(p):
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(main, controls, expected=24):
    arms = defaultdict(lambda: defaultdict(dict))
    hard = set()
    for filename in [main, controls] if controls else [main]:
        for r in read(filename):
            rank = int(r["rank"])
            m = r["method"]
            key = r["history"], r["receipt"]
            val = tuple(
                int(r[k])
                for k in (
                    "kept",
                    "repair",
                    "edit",
                    "joint",
                    "alternate_repair",
                    "symbol",
                )
            )
            prev = arms[m][rank].get(key)
            if prev is not None and (m != "keep" or prev != val):
                raise ValueError("Duplicate or changed replay")
            arms[m][rank][key] = val
            if (
                r.get("source_separation_lower_mm")
                and max(
                    float(r["source_separation_lower_mm"]),
                    float(r["future_separation_lower_mm"]),
                )
                > 6
            ):
                hard.add(rank)
    n = set(arms["keep"])
    if n != set(range(1, expected + 1)) or any(
        set(a) != n or any(len(v) != 4 for v in a.values()) for a in arms.values()
    ):
        raise ValueError("Incomplete fresh cohort")
    for name, subset in (("all", n), ("certified_separated", hard)):
        for m, arm in arms.items():
            subset_rows = [arm[i] for i in sorted(subset)]

            def pair(h, r, rows=subset_rows):
                return [v[h, r] for v in rows]

            yield {
                "group": name,
                "method": m,
                "designs": len(subset),
                "all_four": sum(all(x[3] for x in v.values()) for v in subset_rows),
                "intact_modified": sum(
                    1 - x[0] for h in ("gather", "plain") for x in pair(h, h)
                ),
                "plain_from_gather": sum(x[3] for x in pair("plain", "gather")),
                "gather_from_plain": sum(x[3] for x in pair("gather", "plain")),
                "retained_error_as_gather": sum(
                    not x[1] and x[4] for x in pair("plain", "gather")
                ),
                "failed_to_restore_gather": sum(
                    not x[1] and x[4] for x in pair("gather", "plain")
                ),
                "flattened_intact_gather": sum(
                    not x[1] and x[4] for x in pair("gather", "gather")
                ),
                "joint_total": sum(x[3] for v in subset_rows for x in v.values()),
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("main", "controls", "out"):
        p.add_argument(k, type=Path, nargs="?" if k == "controls" else None)
    p.add_argument("--expected", type=int, default=24)
    a = p.parse_args()
    rows = list(summarize(a.main, a.controls, a.expected))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
