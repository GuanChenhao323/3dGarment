"""Follow an evaluated gather into its own 5 mm edit on the same sparse garment."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from trace_sparse_repairs import by_id


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("mixed", "chain", "edits", "fidelity", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    mixed = json.loads(a.mixed.read_text())
    chain, edits = by_id(a.chain), by_id(a.edits)
    fidelity = json.loads(a.fidelity.read_text())["cases"]
    if len(edits) != 324 or list(edits) != list(chain) or list(edits) != list(fidelity):
        raise ValueError("Expected the three matched 324-garment archives")
    totals = defaultdict(Counter)
    traced = []
    for case in mixed["cases"]:
        gid = case["id"]
        if gid not in chain:
            raise ValueError("Mixed garment absent from the gather edit roster")
        ref = chain[gid]
        target = sorted((ref["short"], ref["long"]))
        if target not in case["gather_pairs"]:
            continue
        good = case["arms"][mixed["reference_arm"]]["all_typed_and_numeric"]
        row = edits[gid]
        trial = row["arms"].get("localized", {})
        record = fidelity[gid]["shape_model"]
        if (
            row.get("shape_prior") != "conditional"
            or bool(trial.get("repair_then_edit")) != record["chain"]
        ):
            raise ValueError("Inconsistent repair/edit outcomes")
        if not trial.get("accepted_repair"):
            reason = "repair_unavailable"
        elif not trial["pre_edit_geometry"]["checks_pass"]:
            reason = "repaired_pattern_fails_checks"
        elif not trial["edit"]["propagated"]:
            reason = "edits_fail"
        elif not record["strict_repair_then_edit"]:
            reason = "chain_pass_without_boundary_gain"
        else:
            reason = "strict_success"
        eligible = row["clean_edit"]["propagated"]
        for scope in ("all", "clean_reference_editable") if eligible else ("all",):
            group = totals[
                scope + ("/intent_correct" if good else "/intent_incomplete")
            ]
            group.update(["n", reason])
        traced.append(
            {
                "id": gid,
                "target": target,
                "typed_and_numeric": good,
                "clean_editable": eligible,
                "outcome": reason,
            }
        )
    with a.out.open("x") as f:
        json.dump(
            {
                "mixed": mixed["eligible"],
                "matched_target": len(traced),
                "outcomes": totals,
                "cases": traced,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
