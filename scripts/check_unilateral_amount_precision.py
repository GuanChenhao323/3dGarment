"""Localize a failed unilateral amount record using neighboring six- and seven-bit ticks."""

import argparse
import math
from copy import deepcopy
from functools import cache
from pathlib import Path

import scipy
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from register_paired_sleeve_bodies import load_yaml
from screen_unselected_sleeve_collisions import ROSTER
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import score
from test_published_single_gather_edits import atomic_table


def run(a):
    p = a.cohort / "protocol.json"
    if scipy.__version__ != "1.14.1" or digest(p) != ROSTER:
        raise ValueError("Source edition or roster changed")
    item = read(p)["roster"][a.rank - 1]
    folder = a.data.joinpath(*item["gid"].split("__"))
    path = folder / (folder.name + "_design_params.yaml")
    if digest(path) != item["design"]:
        raise ValueError("Changed source")
    cfg = load_yaml(path)["design"]
    src = [
        r
        for r in table(a.variable / f"rank_{a.rank}.csv")
        if r["method"] == "packet" and r["mask"] in ("01", "10") and r["joint"] == "0"
    ]
    rows = []

    @cache
    def draft(side, q, length, edit):
        new = deepcopy(cfg)
        new["left"]["sleeve"]["length"]["v"] = length
        for i, b in enumerate((new["left"], new)):
            leaf = b["sleeve"]["connect_ruffle"]
            leaf["v"] = min(leaf["range"][1], q + 0.05 * edit) if i == side else 1.0
        return draft_design(item["gid"], folder, new)

    for r in src:
        side = r["mask"].index("1")
        name = ("left", "right")[side]
        hi = (cfg["left"], cfg)[side]["sleeve"]["connect_ruffle"]["range"][1]
        truth = float(r[name])
        for bits in (6, 7):
            levels = (1 << bits) - 1
            x = (truth - 1) / (hi - 1) * levels
            for tick in sorted({max(1, math.floor(x)), min(levels, math.ceil(x))}):
                q = 1 + tick * (hi - 1) / levels
                grades = [
                    score(
                        draft(side, q, float(r["estimated"]), e),
                        draft(side, truth, float(r["length"]), e),
                    )
                    for e in (False, True)
                ]
                if (
                    bits == 6
                    and tick == round(x)
                    and (
                        q != float(r["selected_" + name])
                        or grades[1][2] != float(r["edit_placed_mm"])
                    )
                ):
                    raise ValueError("Failed to reproduce the original command")
                rows.append(
                    {
                        "rank": a.rank,
                        "half": r["half"],
                        "mask": r["mask"],
                        "damage": r["damage"],
                        "bits": bits,
                        "tick": tick,
                        "nearest": int(tick == round(x)),
                        "amount": q,
                        "repair_flat_mm": grades[0][1],
                        "edit_flat_mm": grades[1][1],
                        "edit_placed_mm": grades[1][2],
                        "joint": int(
                            all(
                                ok and mm is not None and mm <= 3
                                for ok, _, mm in grades
                            )
                        ),
                    }
                )
    if rows:
        atomic_table(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "variable", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("rank", type=int)
    run(p.parse_args())
