"""Select the environment on the source release and report target CAD scores without querying the target."""

import argparse
import csv
from pathlib import Path


def table(path, version):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    by_rank = {int(x["rank"]): x for x in rows}
    if not rows or len(by_rank) != len(rows) or {x["scipy"] for x in rows} != {version}:
        raise ValueError("Incomplete or mismatched environment")
    return by_rank


def run(a):
    old = table(a.old, "1.14.1")
    now = table(a.current, "1.15.3")
    if old.keys() != now.keys():
        raise ValueError("Different registered cases")
    rows = []
    for n in sorted(now):
        x, y = now[n], old[n]

        def key(row):
            return int(row["missing_source_links"]), float(row["source_upper_mm"])

        picked = y if not a.current_default and key(y) < key(x) else x
        rows.append(
            {
                "rank": n,
                "selected": picked["scipy"],
                "current_source_pass": x["source_pass"],
                "older_source_pass": y["source_pass"],
                "selected_source_pass": picked["source_pass"],
                "current_target": x["target_pass"],
                "older_target": y["target_pass"],
                "selected_target": picked["target_pass"],
                "current_sleeve_mm": x["target_sleeve_mm"],
                "older_sleeve_mm": y["target_sleeve_mm"],
                "selected_sleeve_mm": picked["target_sleeve_mm"],
                "oracle_either": max(int(x["target_pass"]), int(y["target_pass"])),
            }
        )
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("current", "old", "out"):
        p.add_argument(k, type=Path)
    p.add_argument(
        "--current-default",
        action="store_true",
        help="Use the current generator when a separate source-based version selection is unavailable",
    )
    run(p.parse_args())
