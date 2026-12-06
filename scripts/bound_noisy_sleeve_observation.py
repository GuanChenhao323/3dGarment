"""Find incompatible histories sharing a noisy source measurement and the same receipt."""

import argparse
from functools import cache
from itertools import combinations
from pathlib import Path

import scipy
from bound_ambiguous_native_histories import placed_separation
from compare_variable_sleeve_receipts import compatible_bound
from decode_native_six_bit_file import receipt_hash
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_joint_native_handoff import EDITIONS, SLEEVE_SOURCE, sleeves
from test_measured_seam_budget import readings
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table


def run(a):
    edition = EDITIONS.index(scipy.__version__)
    if edition != 1 or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE:
        raise ValueError("Witnesses require the verified incoming drafting edition")
    info = read(a.prior / "protocol.json")
    plan = a.cohort / "protocol.json"
    if info["cohort"] != digest(plan):
        raise ValueError("Changed source cohort")
    item = read(plan)["roster"][info["rank"] - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    path = folder / (folder.name + "_design_params.yaml")
    if digest(path) != item["design"]:
        raise ValueError("Changed template")
    cfg = load_yaml(path)["design"]

    @cache
    def cut(length, side):
        return draft_design(gid, folder, settings(cfg, side, length))

    a.out.mkdir(parents=True, exist_ok=True)
    summary, pairs = [], []
    for side in ("left", "right"):
        rows = sorted(
            (
                r
                for r in table(a.prior / "scores.csv")
                if int(r["edition"]) == edition
                and r["side"] == side
                and r["method"] == "proportional"
            ),
            key=lambda r: int(r["stratum"]),
        )
        if [int(r["stratum"]) for r in rows] != list(range(16)):
            raise ValueError("Missing registered source commands")
        params = [float(r["length"]) for r in rows]
        marks = []
        for r, v in zip(rows, params, strict=True):
            join = ((r["panel_a"], int(r["edge_a"])), (r["panel_b"], int(r["edge_b"])))
            marks.append(readings(cut(v, side))[join])
        if (
            len({(r["panel_a"], r["edge_a"], r["panel_b"], r["edge_b"]) for r in rows})
            != 1
        ):
            raise ValueError("Source measurement changed across commands")
        if len({receipt_hash(cut(v, "both")) for v in params}) != 1:
            raise ValueError("Received specifications differ across histories")
        conflicts = {radius: set() for radius in (0.0, 0.5, 1.0, 2.0)}
        for i, j in combinations(range(len(rows)), 2):
            delta = abs(marks[i] - marks[j])
            if delta > 4.0:
                continue
            gaps = [
                placed_separation(cut(params[i], state), cut(params[j], state))
                for state in (side, "edit_" + side)
            ]
            separated = any(g is not None and g > 6.0 for g in gaps)
            for radius, edges in conflicts.items():
                if separated and delta <= 2 * radius:
                    edges.add((i, j))
            pairs.append(
                {
                    "side": side,
                    "a": i,
                    "b": j,
                    "read_a_mm": marks[i],
                    "read_b_mm": marks[j],
                    "common_reading_mm": (marks[i] + marks[j]) / 2,
                    "gap_mm": delta,
                    "repair_mm": gaps[0],
                    "edit_mm": gaps[1],
                }
            )
        for radius, edges in conflicts.items():
            summary.append(
                {
                    "side": side,
                    "radius_mm": radius,
                    "commands": len(rows),
                    "conflicts": len(edges),
                    "guaranteed_success_upper": compatible_bound(len(rows), edges),
                }
            )
    atomic_table(a.out / "pairs.csv", pairs)
    atomic_table(a.out / "bounds.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "prior", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
