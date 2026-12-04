"""Audit four-way CAD success and shared-input consistency for native sleeve histories."""

import argparse
from pathlib import Path

from summarize_complete_published_frozen import read
from trace_sleeve_decisions_to_edits import save

METHODS = (
    "unchanged",
    "trust_left",
    "trust_right",
    "received_ruler",
    "query_when_split",
    "always_declare",
    "declared_ratio",
)


def run(a):
    evidence = {
        (int(r["rank"]), r["enrollment"], r["gathered_side"]): r
        for r in read(a.bounds)
        if r["operation"] == "edit"
    }
    data = read(a.actions)
    grid = {
        (
            int(r["rank"]),
            r["enrollment"],
            r["gathered_side"],
            r["history"],
            r["method"],
        ): r
        for r in data
    }
    if len(grid) != len(data) or set(grid) != {
        (*k, h, m) for k in evidence for h in ("plain", "gather") for m in METHODS
    }:
        raise ValueError("Incomplete native history executions")
    designs = {k[:2] for k in evidence}
    if set(evidence) != {(*k, s) for k in designs for s in ("left", "right")}:
        raise ValueError("Incomplete orientations")
    for key, b in evidence.items():
        for m in METHODS:
            plain, gather = (grid[(*key, h, m)] for h in ("plain", "gather"))
            for row in (plain, gather):
                if row["same_flat"] != b["same_flat_native_sorted"] or int(
                    row["joint"]
                ) != int(row["repair"]) * int(row["edit"]):
                    raise ValueError("Inconsistent collision evidence or operation")
                if m == "query_when_split":
                    sent = row["left_reads_gather"] != row["right_reads_gather"]
                    control = grid[
                        (
                            *key,
                            row["history"],
                            "always_declare" if sent else "received_ruler",
                        )
                    ]
                    if int(row["source_bits"]) != sent or any(
                        row[k] != control[k]
                        for k in ("selected", "repair", "edit", "joint")
                    ):
                        raise ValueError(
                            "Conditional receiver differs from its control"
                        )
            if b["same_flat_native_sorted"] == "1":
                if any(
                    plain[k] != gather[k]
                    for k in ("left_reads_gather", "right_reads_gather")
                ):
                    raise ValueError("Different measurements on the same flat paper")
                no_source = m not in ("declared_ratio", "always_declare") and all(
                    not int(r["source_bits"] or 0) for r in (plain, gather)
                )
                if no_source:
                    if plain["selected"] != gather["selected"]:
                        raise ValueError("Blind decision depends on the hidden history")
                    if (
                        float(b["rigid_common_lower_mm"]) > 3
                        and plain["edit"] == gather["edit"] == "1"
                    ):
                        raise ValueError(
                            "Identical observation violates the certified edit bound"
                        )
    out = []
    for subset in ("all", "exact_flat", "distinct_flat"):
        cohort = [
            k
            for k in designs
            if subset == "all"
            or all(
                evidence[(*k, s)]["same_flat_native_sorted"]
                == ("1" if subset == "exact_flat" else "0")
                for s in ("left", "right")
            )
        ]
        for m in METHODS:
            trials = [
                [
                    grid[(*k, s, h, m)]
                    for s in ("left", "right")
                    for h in ("plain", "gather")
                ]
                for k in cohort
            ]
            out.append(
                {
                    "subset": subset,
                    "method": m,
                    "designs": len(cohort),
                    "receipts": 4 * len(cohort),
                    "source_bits": None
                    if m == "declared_ratio"
                    else sum(
                        int(r["source_bits"] or 0) for group in trials for r in group
                    ),
                    "all_repairs": sum(
                        all(r["repair"] == "1" for r in group) for group in trials
                    ),
                    "all_edits": sum(
                        all(r["edit"] == "1" for r in group) for group in trials
                    ),
                    "all_joint": sum(
                        all(r["joint"] == "1" for r in group) for group in trials
                    ),
                    "receipt_joint": sum(
                        int(r["joint"]) for group in trials for r in group
                    ),
                }
            )
    save(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("bounds", "actions", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
