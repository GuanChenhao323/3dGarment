"""Hold query decisions fixed and exchange only the packet returned by the author."""

import argparse
import csv
from pathlib import Path

from score_mixed_sleeve_query_budget import ARMS, index
from summarize_mixed_export_edits import read


def capped(rows, priority, name):
    fallback, source = index(rows, "never"), index(rows, "always")
    order = index(rows, priority)
    for arm in ARMS:
        keys = sorted(
            (key for key in order if key[1] == arm),
            key=lambda k: (-int(order[k]["query"]), k[0]),
        )
        remaining = len(keys)
        for key in keys:
            # The receiver has not seen this packet's length when it makes its request.
            ask = remaining >= 2
            chosen = source[key] if ask else fallback[key]
            remaining -= int(chosen["bytes"])
            yield dict(chosen, method=name)


def replay(queries, records):
    fallback = index(queries, "never")
    old = index(records, "measured_6")
    new = index(records, "declared_parameters_7")
    if not fallback:
        raise ValueError("Missing receiver-only baseline")
    rows = []
    for method in sorted({r["method"] for r in queries}):
        decisions = index(queries, method)
        if not decisions.keys() == fallback.keys() == old.keys() == new.keys():
            raise ValueError("Unmatched rank/receipt pairs")
        for key, original in decisions.items():
            ask = int(original["query"])
            control = old[key] if ask else fallback[key]
            revised = new[key] if ask else fallback[key]
            if original["source_mask"] != revised["source_mask"] or any(
                original[k] != control[k]
                for k in ("bytes", "selected", "repair", "edit", "joint")
            ):
                raise ValueError("Frozen source-query result changed")
            rows.append(
                dict(
                    rank=key[0],
                    arm=key[1],
                    method=method,
                    query=ask,
                    **{
                        k: revised[k]
                        for k in (
                            "source_mask",
                            "bytes",
                            "selected",
                            "exact",
                            "repair",
                            "edit",
                            "joint",
                            "repair_mm",
                            "edit_mm",
                        )
                    },
                )
            )
    budgeted = []
    for priority, name in (
        ("never", "budget_enrollment"),
        ("head_edit_disagreement", "budget_edit_first"),
        ("head_side_disagreement", "budget_side_first"),
    ):
        budgeted.extend(capped(rows, priority, name))
    return rows + budgeted


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("queries", "precision", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    rows = replay(read(args.queries), read(args.precision))
    with args.out.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
