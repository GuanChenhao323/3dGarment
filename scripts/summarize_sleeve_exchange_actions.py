"""Join disjoint native score batches against a single enrolled two-way exchange."""

import argparse
import csv
from pathlib import Path

from score_mixed_sleeve_query_budget import ARMS, index
from summarize_mixed_export_edits import read


def summarize(ticks, batches):
    full = index(ticks)
    grades = index([row for batch in batches for row in batch])
    ranks = sorted({n for n, _ in full})
    if (
        not ranks
        or ranks != list(range(1, len(ranks) + 1))
        or set(grades) != set(full)
        or set(full) != {(n, arm) for n in ranks for arm in ARMS}
    ):
        raise ValueError("Different or incomplete native grade batches")
    for key, row in full.items():
        if any(
            grades[key][k] != v for k, v in row.items() if not k.startswith("batch_")
        ):
            raise ValueError("Prediction or refinement decision changed")
        for method, flag in (("base", "base_exact"), ("exchange", "refined_exact")):
            if int(row[flag]) and any(
                grades[key][method + "_" + k] != grades[key]["full_" + k]
                for k in ("repair", "edit", "repair_mm", "edit_mm", "edit_cap_mm")
            ):
                raise ValueError("Equal decoded values yielded unequal native scores")
    out = []
    for method in ("base", "exchange", "full"):
        paired = []
        for arm in ARMS:
            selected = [full[n, arm] for n in ranks]
            b = sum(r["source_mask"] == "11" for r in selected)
            extra = sum(int(r["requested"]) for r in selected)
            if any(
                (int(r["batch_base"]), int(r["batch_bitmap"]), int(r["batch_reply"]))
                != (len(ranks), (b + 7) // 8, extra)
                for r in selected
            ):
                raise ValueError("Whole-roster transaction size changed")
            fwd = len(ranks) + {"base": 0, "exchange": extra, "full": b}[method]
            back = (b + 7) // 8 if method == "exchange" else 0
            accepted = {
                n
                for n in ranks
                if all(
                    int(grades[n, arm][method + "_" + k]) for k in ("repair", "edit")
                )
            }
            paired.append(accepted)
            out.append(
                {
                    "method": method,
                    "arm": arm,
                    "n": len(ranks),
                    "bilateral": b,
                    "forward": fwd,
                    "reverse": back,
                    "total": fwd + back,
                    "repair": sum(
                        int(grades[n, arm][method + "_repair"]) for n in ranks
                    ),
                    "edit": sum(int(grades[n, arm][method + "_edit"]) for n in ranks),
                    "joint": len(accepted),
                    "failed": " ".join(str(n) for n in ranks if n not in accepted),
                }
            )
        for row in out[-2:]:
            row["both_receipts"] = len(set.intersection(*paired))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ticks", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("batches", type=Path, nargs="+")
    args = p.parse_args()
    rows = summarize(read(args.ticks), [read(x) for x in args.batches])
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
