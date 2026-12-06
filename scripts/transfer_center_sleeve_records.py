"""Compare center and endpoint unilateral bytes on the same natural published cuts."""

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

from sewable.core import sleeve_prefix


def run(a):
    plan = a.cohort / "protocol.json"
    prior = read(a.endpoint / "protocol.json")
    if prior["cohort"] != digest(plan) or prior["edition"] != scipy.__version__:
        raise ValueError("Different source roster or drafting environment")
    cases = [
        (i, x)
        for i, x in enumerate(read(plan)["roster"], 1)
        if x["mask"] in ("10", "01")
    ]
    earlier = index(table(a.endpoint / "scores.csv"))
    if set(earlier) != {(i, arm) for i, _ in cases for arm in ARMS}:
        raise ValueError("Incomplete historical commands")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "codec": digest(Path(sleeve_prefix.__file__)),
            "baseline": digest(a.endpoint / "scores.csv"),
            "cohort": digest(plan),
            "edition": scipy.__version__,
            "arms": list(ARMS),
        },
    )
    all_rows = []
    for rank, item in cases:
        path = a.out / f"rank_{rank}.csv"
        if not path.exists():
            rows = []
            for arm, incoming in zip(ARMS, ((1.0, 1.0), (1.5, 1.5)), strict=True):
                previous = earlier[rank, arm]
                actions = prepare_actions(a.data, item, incoming)
                mask, amounts, bounds = item["mask"], actions.declared, actions.bounds
                endpoint = sleeve_prefix.pack_prefix(mask, amounts, bounds)
                if previous["mask"] != mask or endpoint != bytes(
                    [int(previous["new_byte"])]
                ):
                    raise ValueError("Changed source byte or side")
                center = sleeve_prefix.pack_center_unilateral(mask, amounts, bounds)
                decoded = sleeve_prefix.unpack_center_unilateral(center, bounds)
                repair, edit = actions.grade(decoded)
                rows.append(
                    {
                        "rank": rank,
                        "arm": arm,
                        "mask": mask,
                        "endpoint_byte": endpoint[0],
                        "center_byte": center[0],
                        "endpoint_pass": previous["joint"],
                        "center_pass": int(repair["full"] and edit["full"]),
                        "endpoint_repair_mm": previous["repair_mm"],
                        "endpoint_edit_mm": previous["edit_mm"],
                        "center_repair_mm": repair["sleeve_mm"],
                        "center_edit_mm": edit["sleeve_mm"],
                        "center_cap_mm": edit["cap_mm"],
                    }
                )
            atomic_table(path, rows)
        all_rows.extend(table(path))
    atomic_table(a.out / "scores.csv", all_rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "endpoint", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
