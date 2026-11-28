"""Pair localized repair, editing and clean-reference fidelity across the complete gather cohort."""

import argparse
import json
from pathlib import Path

import numpy as np
from score_repair_chain import paired
from trace_sparse_repairs import by_id


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("edits", "reference", "out"):
        ap.add_argument("--" + name, required=True, type=Path)
    args = ap.parse_args()
    original = json.loads(args.reference.read_text())
    report = {"n": 324, "arms": {}}
    order, clean = None, None
    outcomes = {}
    draws = np.random.default_rng(0).integers(324, size=(5000, 324))
    for rule in ("model", "length", "equal"):
        table = by_id(args.edits / f"{rule}_324.jsonl")
        if len(table) != 324 or (order is not None and list(table) != order):
            raise ValueError("Study cohorts differ")
        order = list(table)
        clean_pass = [r["clean_edit"]["propagated"] for r in table.values()]
        if clean is not None and clean != clean_pass:
            raise ValueError("The clean reference edit differs between arms")
        clean = clean_pass
        outcomes[rule] = {}
        counts = {}
        for solver in ("bounded", "localized"):
            trials = [r["arms"].get(solver, {}) for r in table.values()]
            joint = np.array([a.get("repair_then_edit", False) for a in trials])
            outcomes[rule][solver] = joint
            counts[solver] = {
                "repair_then_edit": int(joint.sum()),
                "also_clean_reference_edit_passes": int(np.sum(joint & clean)),
                "edit_passes_including_raw_fallback": sum(
                    a.get("edit", {}).get("propagated", False) for a in trials
                ),
            }
        if (
            counts["bounded"]["repair_then_edit"]
            != original["arms"][rule]["bounded"]["repair_then_edit"]
        ):
            raise ValueError("Archived bounded chain differs")
        match = [
            r["arms"]
            for r in table.values()
            if r["clean_edit"]["propagated"]
            and all(
                r["arms"].get(k, {}).get("repair_then_edit")
                for k in ("bounded", "localized")
            )
        ]
        distances = {}
        for delta in (0, 5):
            key = f"clean_reference_mae_{delta}_mm"
            error = {
                k: np.array([r[k][key] for r in match])
                for k in ("bounded", "localized")
            }
            if match:
                diff = error["localized"] - error["bounded"]
                boot = np.random.default_rng(0).integers(
                    len(match), size=(5000, len(match))
                )
                distances[delta] = {
                    "mean_mm": {k: float(v.mean()) for k, v in error.items()},
                    "difference_mm": float(diff.mean()),
                    "paired_ci95_mm": np.percentile(
                        diff[boot].mean(1), [2.5, 97.5]
                    ).tolist(),
                }
        counts["common_clean_and_both_chain_pass"] = len(match)
        counts["common_reference_distances"] = distances
        counts["localized_minus_bounded"] = paired(
            outcomes[rule]["localized"], outcomes[rule]["bounded"], draws
        )
        report["arms"][rule] = counts
    report["clean_reference_edit_passes"] = sum(clean)
    report["localized_model_minus_control"] = {
        rule: paired(outcomes["model"]["localized"], outcomes[rule]["localized"], draws)
        for rule in ("length", "equal")
    }
    with args.out.open("x") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
