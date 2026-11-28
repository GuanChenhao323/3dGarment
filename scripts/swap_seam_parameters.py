"""Cross two predictors' numeric parameters where their seam type and long side agree."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

from compare_visible_repairs import SEAMS, pair
from trace_sparse_repairs import by_id


def indexed(graph):
    rows = defaultdict(list)
    for c in graph["constraints"]:
        if c[0] in SEAMS:
            rows[pair(c[1], c[2])].append(c)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "donor", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    base, donor = by_id(args.base), by_id(args.donor)
    if base.keys() != donor.keys():
        raise ValueError("Prediction IDs differ")
    counts = Counter()
    with args.out.open("x") as stream:
        for gid, record in base.items():
            changed = 0
            try:
                graph = json.loads(record["text"])
                candidates = indexed(json.loads(donor[gid]["text"]))
                for key, rows in indexed(graph).items():
                    alternative = candidates.get(key, [])
                    if len(rows) != 1 or len(alternative) != 1:
                        continue
                    row, value = rows[0], alternative[0]
                    if (
                        row[0] in ("ease", "gather")
                        and row[:3] == value[:3]
                        and len(value) == 4
                        and len(row) == 4
                        and math.isfinite(value[3])
                        and value[3] != row[3]
                    ):
                        row[3] = value[3]
                        changed += 1
            except (KeyError, IndexError, ValueError, TypeError) as exc:
                result = dict(record, swap_failure=str(exc))
                counts["unprocessed"] += 1
            else:
                result = dict(record, text=json.dumps(graph) if changed else record["text"])
                counts["changed_parameters"] += changed
                counts["changed_records"] += bool(changed)
            print(json.dumps(result), file=stream)
    print(json.dumps({"records": len(base), **counts}))


if __name__ == "__main__":
    main()
