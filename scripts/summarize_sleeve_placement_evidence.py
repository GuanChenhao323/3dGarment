"""Compare matched unilateral decisions, grouping the four diagnostic designs separately."""

import argparse
from pathlib import Path
from statistics import median

from summarize_complete_published_frozen import read
from trace_sleeve_decisions_to_edits import save


def run(a):
    rows = read(a.scores)
    cohort = {(int(r["rank"]), r["history"]) for r in read(a.trace)}
    table = {(int(r["rank"]), r["history"], r["damage"], r["method"]): r for r in rows}
    if len(rows) != len(table) or set(table) != {
        (*k, s, m)
        for k in cohort
        for s in ("left", "right")
        for m in ("placement", "paper")
    }:
        raise ValueError("Incomplete unilateral placement comparison")
    for k in cohort:
        for side in ("left", "right"):
            one = table[(*k, side, "placement")]
            two = table[(*k, side, "paper")]
            if (
                one["available"] != two["available"]
                or one["available"] != table[(*k, "left", "placement")]["available"]
            ):
                raise ValueError("Different feasible inputs")
            for r in (one, two):
                if int(r["joint"]) != int(r["repair"]) * int(r["edit"]) or (
                    r["selected"] not in ("0", "1") and r["available"] == "1"
                ):
                    raise ValueError("Invalid placement decision")
                if int(r["correct"]) != int(
                    r["selected"] == str(int(k[1] == "gather"))
                ):
                    raise ValueError("Class score changed")
            if one["available"] == "1" and any(
                one[col] != table[(*k, "left", "placement")][col]
                for col in ("fitted_q", "plain_mm", "gather_mm", "selected")
            ):
                raise ValueError(
                    "Unilateral boundary replacement changed the retained placements"
                )
    output = []
    for subset in ("all", "diagnostic_four", "remaining", "gather", "plain"):
        keys = [
            k
            for k in cohort
            if subset == "all"
            or subset == k[1]
            or subset == "diagnostic_four"
            and k[0] <= 2
            or subset == "remaining"
            and k[0] > 2
        ]
        for m in ("paper", "placement"):
            cuts = [table[(*k, s, m)] for k in keys for s in ("left", "right")]

            def joint(k, method):
                return all(
                    int(table[(*k, s, method)]["joint"]) for s in ("left", "right")
                )

            left = [
                table[(*k, "left", m)]
                for k in keys
                if table[(*k, "left", m)]["available"] == "1"
            ]
            margins = (
                [abs(float(r["gather_mm"]) - float(r["plain_mm"])) for r in left]
                if m == "placement"
                else []
            )
            output.append(
                {
                    "subset": subset,
                    "method": m,
                    "designs": len(keys),
                    "receipts": len(cuts),
                    "available_designs": len(left),
                    "class_correct": sum(int(r["correct"]) for r in cuts),
                    "both_directions_joint": sum(joint(k, m) for k in keys),
                    "gains": sum(joint(k, m) and not joint(k, "paper") for k in keys),
                    "losses": sum(joint(k, "paper") and not joint(k, m) for k in keys),
                    "margin_median_mm": median(margins) if margins else None,
                    "margin_over_2mm": sum(x > 2 for x in margins) if margins else None,
                }
            )
    save(a.out, output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("trace", "scores", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
