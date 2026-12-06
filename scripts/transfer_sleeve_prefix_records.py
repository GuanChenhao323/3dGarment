"""Pair one-byte unilateral records on the published cuts in three registered cohorts."""

import argparse
from pathlib import Path

import scipy
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from score_mixed_sleeve_query_budget import ARMS, index
from summarize_mixed_export_edits import read as table
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_prefix import pack_prefix, unpack_prefix
from sewable.core.sleeve_record import pack_sleeves, unpack_sleeves


def run(a):
    plan = a.cohort / "protocol.json"
    prior = a.cohort / "author_screen"
    if read(prior / "protocol.json")["cohort"] != digest(plan):
        raise ValueError("Historical controls do not match this cohort")
    cases = [
        (i, x)
        for i, x in enumerate(read(plan)["roster"], 1)
        if x["mask"] in ("10", "01")
    ]
    base = index(table(prior / "scores.csv"))
    if set(base) != {(i, arm) for i, _ in cases for arm in ARMS}:
        raise ValueError("Incomplete paired control")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "baseline": digest(prior / "scores.csv"),
            "script": digest(Path(__file__)),
            "edition": scipy.__version__,
        },
    )
    all_rows = []
    for rank, item in cases:
        path = a.out / f"rank_{rank}.csv"
        if not path.exists():
            rows = []
            for arm, incoming in zip(ARMS, ((1.0, 1.0), (1.5, 1.5)), strict=True):
                actions = prepare_actions(a.data, item, incoming)
                mask, amounts, bounds = item["mask"], actions.declared, actions.bounds
                old = pack_sleeves(mask, amounts, bounds)
                new = pack_prefix(mask, amounts, bounds)
                if len(old) != len(new) or len(new) != 1:
                    raise ValueError("Unequal record sizes")
                before = actions.grade(unpack_sleeves(old, bounds))
                after = actions.grade(unpack_prefix(new, bounds))
                previous = base[rank, arm]
                old_joint = int(before[0]["full"] and before[1]["full"])
                if old_joint != int(previous["original_joint"]):
                    raise ValueError(f"Historical baseline disagrees at {rank}, {arm}")
                if (
                    previous["sent_bytes"] == "1"
                    and abs(float(previous["edit_mm"]) - before[1]["sleeve_mm"]) > 1e-6
                ):
                    raise ValueError("Native editing discrepancy changed")
                rows.append(
                    {
                        "rank": rank,
                        "arm": arm,
                        "mask": mask,
                        "old_byte": old[0],
                        "new_byte": new[0],
                        "original": old_joint,
                        "screened": previous["joint"],
                        "screened_bytes": previous["sent_bytes"],
                        "joint": int(after[0]["full"] and after[1]["full"]),
                        "repair": int(after[0]["full"]),
                        "edit": int(after[1]["full"]),
                        "old_edit_mm": before[1]["sleeve_mm"],
                        "repair_mm": after[0]["sleeve_mm"],
                        "edit_mm": after[1]["sleeve_mm"],
                        "cap_mm": after[1]["cap_mm"],
                    }
                )
            atomic_table(path, rows)
        all_rows.extend(table(path))
    atomic_table(a.out / "scores.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
