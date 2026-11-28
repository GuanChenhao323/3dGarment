"""Separate recovery of the clean reference from compliance with the independent checker."""

import argparse
import json
from pathlib import Path

from trace_sparse_repairs import by_id


def summarize(rows):
    return {
        "n": len(rows),
        "exact_clean_within_budget": sum(r["outside_budget"] == 0 for r in rows),
        "changed_slots": sum(r["changed_slots"] for r in rows),
        "slots_outside_budget": sum(r["outside_budget"] for r in rows),
        "geometry": {
            k: {
                "checker_pass": sum(r[k]["checks_pass"] for r in rows),
                "mean_mae_mm": sum(r[k]["mae_mm"] for r in rows) / len(rows),
            }
            for k in ("raw", "clipped_oracle", "clean")
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("oracle", "out"):
        ap.add_argument("--" + key, required=True, type=Path)
    ap.add_argument(
        "--geometry",
        type=Path,
        help="Directory containing the three sparse repair geometry arms",
    )
    args = ap.parse_args()
    data = by_id(args.oracle)
    if len(data) != 500 or any(
        r["clean"]["mae_mm"] != 0 or r["budget_mm"] != 5 for r in data.values()
    ):
        raise ValueError("Incomplete cohort or restoration protocol mismatch")
    report = {"all": summarize(list(data.values())), "strata": {}}
    arms = {}
    if args.geometry:
        for name in ("model", "length", "equal"):
            arms[name] = by_id(args.geometry / f"sparse_{name}.jsonl")
            if list(arms[name]) != list(data) or any(
                arms[name][k]["raw"] != v["raw"] for k, v in data.items()
            ):
                raise ValueError("Different input geometries")
    for passed, group in ((True, "clean_passes"), (False, "clean_fails")):
        ids = [gid for gid, r in data.items() if r["clean"]["checks_pass"] == passed]
        summary = summarize([data[gid] for gid in ids]) if ids else {"n": 0}
        summary["repairs"] = {}
        for name, records in arms.items():
            result = {}
            for stage in ("standard", "bounded"):
                count = preserved = 0
                for gid in ids:
                    r = records[gid]
                    accepted = r["solver_accepted"] or (
                        stage == "bounded" and r.get("budget_recovered", False)
                    )
                    joint = bool(accepted and r[stage]["checks_pass"])
                    count += joint
                    preserved += (
                        joint and r[stage]["mae_mm"] <= r["raw"]["mae_mm"] + 1e-6
                    )
                result[stage] = {
                    "joint": count,
                    "joint_and_mae_no_worse_than_raw": preserved,
                }
            summary["repairs"][name] = result
        report["strata"][group] = summary
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
