"""Look for incompatible target outlines among two native products of the same settings."""

import argparse
from pathlib import Path

import numpy as np
from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from exchange_blind_sleeves import prefix
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_mixed_missing_gathers import prepare_actions
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode


def strongest(left, right):
    left, right = load_garmentcode(left), load_garmentcode(right)
    best = (0.0, "", 0)
    maximum = 0.0
    for side in ("left", "right"):
        for half in ("f", "b"):
            label = f"{side}_sleeve_{half}"
            a, b = left.panels[label], right.panels[label]
            if not np.array_equal(a.endpoints, b.endpoints):
                raise ValueError("Different native sleeve topology")
            for i, (e, f) in enumerate(zip(a.edges, b.edges, strict=True)):
                low, high = edge_bounds(e, f, 0.025, best[0])
                if low > best[0]:
                    best = (float(low), label, i)
                maximum = max(maximum, float(high))
    return (*best, maximum)


def run(a):
    plan = a.cohort / "protocol.json"
    previous = read(a.pairs / "protocol.json")
    if previous["cohort"] != digest(plan):
        raise ValueError("Changed native pair roster")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "pair_trial": digest(a.pairs / "protocol.json"),
            "code": digest(Path(__file__)),
            "criterion": "same three-byte prefix and shared received cut; maximum matched sleeve edge distance lower bound > 6 mm at repair or permitted edit; registered corresponding endpoints",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        if item["mask"] != "11":
            continue
        act = prepare_actions(a.data, item)
        before, after = act.draft(act.declared), act.draft(act.future(act.declared))
        sample = a.data.joinpath(*item["gid"].split("__"))
        cfg = load_yaml(sample / (sample.name + "_design_params.yaml"))["design"]
        same = int(prefix(act.source, cfg) == prefix(before, cfg))
        for stage, x, y in (
            ("repair", act.source, before),
            ("edit", act.target, after),
        ):
            lower, panel, edge, upper = strongest(x, y)
            rows.append(
                {
                    "rank": rank,
                    "stage": stage,
                    "same_prefix": same,
                    "lower_mm": lower,
                    "upper_mm": upper,
                    "panel": panel,
                    "edge": edge,
                    "incompatible": int(same and lower > 6),
                }
            )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "cohort", "pairs", "out"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
