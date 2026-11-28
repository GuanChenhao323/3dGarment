"""Count exact collisions in local seam observations among distinct validation designs."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

from compare_visible_repairs import SEAMS, pair


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--records", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    groups = {name: defaultdict(list) for name in ("lengths", "named_lengths")}
    with args.records.open() as stream:
        records = list(map(json.loads, islice(stream, 500)))
    if len({r["id"] for r in records}) != 500:
        raise ValueError("Expected the complete frozen 500 validation records")
    for r in records:
        labels = {
            pair(*c[1:3]): c
            for c in json.loads(r["messages"][-1]["content"][0]["text"])["constraints"]
            if c[0] in SEAMS
        }
        for a, b, _, la, lb in json.loads(r["geometry_text"])["stitches"]:
            sides = pair(a, b)
            c = labels[sides]
            lengths = (la, lb) if tuple(a) == sides[0] else (lb, la)
            row = (r["design_id"], r["id"], sides, lengths, c)
            groups["lengths"][tuple(sorted(lengths))].append(row)
            groups["named_lengths"][sides, lengths].append(row)
    results = {}
    for name, table in groups.items():
        conflicting = 0
        lower_bound = 0
        observations = 0
        examples = []
        for rows in table.values():
            counts = Counter(r[-1][0] for r in rows)
            if len(counts) <= 1 or len({r[0] for r in rows}) <= 1:
                continue
            conflicting += 1
            observations += len(rows)
            lower_bound += len(rows) - max(counts.values())
            if len(examples) < 5:
                first = rows[0]
                other = next((r for r in rows if r[0] != first[0] and r[-1][0] != first[-1][0]), None)
                if other is not None:
                    examples.append([first, other])
        results[name] = {
            "keys": len(table),
            "cross_design_conflicting_keys": conflicting,
            "observations_in_conflicts": observations,
            "unavoidable_type_errors_at_least": lower_bound,
            "examples": examples,
        }
    with args.out.open("x") as f:
        json.dump(
            {
                "garments": len(records),
                "visible_seams": sum(map(len, groups["lengths"].values())),
                "features": results,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
