"""Audit outcome sensitivity to unresolved priorities within observed ruler/width cells."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from allocate_sleeve_question_bits import readrows, write
from scipy.optimize import linear_sum_assignment


def audit(directory):
    hidden = json.loads((directory / "pairing_private.json").read_text())
    name = {(r["rank"], r["history"], r["condition"]): r["receipt"] for r in hidden}
    by = defaultdict(dict)
    for r in readrows(directory / "cad_all.csv"):
        if r["overhead"] == "0" and r["policy"] in (
            "all_class",
            "all_amount",
            "no_questions",
        ):
            by[name[int(r["rank"]), r["history"], r["condition"]]][r["action"]] = int(
                r["joint"]
            )
    alloc = defaultdict(lambda: defaultdict(list))
    for r in readrows(directory / "allocation.csv"):
        alloc[r["overhead"], r["policy"]][r["ruler"], r["width"]].append(r)
    rows = []
    for (overhead, policy), groups in alloc.items():
        total = lo = hi = actual = 0
        for items in groups.values():
            n = len(items)
            labels = [r["action"] for r in items]
            matrix = np.array(
                [[by[r["receipt"]][act] for act in labels] for r in items]
            )
            total += float(matrix.sum()) / n
            actual += int(np.trace(matrix))
            ii, jj = linear_sum_assignment(matrix)
            lo += int(matrix[ii, jj].sum())
            ii, jj = linear_sum_assignment(-matrix)
            hi += int(matrix[ii, jj].sum())
        rows.append(
            {
                "overhead": overhead,
                "policy": policy,
                "actual": actual,
                "conditional_uniform": total,
                "conditional_min": lo,
                "conditional_max": hi,
            }
        )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    write(a.out / "tie_audit.csv", audit(a.out))
