"""Test the 95-level endpoint and cell-center encodings on off-grid source gathers."""

import argparse
from copy import deepcopy
from functools import cache
from math import floor
from pathlib import Path

import scipy
from decode_native_six_bit_file import receipt_hash
from derive_native_length_plateau import SLEEVE_SOURCE, sleeves
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from screen_unselected_sleeve_collisions import ROSTER
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import score
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_prefix import pack_prefix, unpack_prefix


TICKS = (0.01, 0.25, 0.5, 1, 1.5, 23, 23.5, 47, 47.5, 71, 71.5, 93.5, 94, 94.5, 95)


def center_wire(q, upper):
    # The side and nonzero state are known. Reuse the 95 right-gather byte values.
    cell = min(94, floor((q - 1.0) / (upper - 1.0) * 95))
    return bytes((96 + cell,))


def center_decode(wire, upper):
    if len(wire) != 1 or not 96 <= wire[0] <= 190:
        raise ValueError("Expected a right-gather byte")
    return 1.0 + (wire[0] - 96 + 0.5) * (upper - 1.0) / 95


def run(a):
    frozen = read(a.original / "protocol.json")
    plan = a.cohort / "protocol.json"
    baseline = a.variable / "rank_2.csv"
    if (
        frozen["cohort"] != ROSTER
        or digest(plan) != ROSTER
        or frozen["rank"] != 2
        or frozen["half"] != 0
        or frozen["side"] != "right"
        or digest(baseline) != frozen["baseline"]
        or scipy.__version__ != "1.14.1"
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Different diagnostic history or native environment")
    item = read(plan)["roster"][1]
    folder = a.data.joinpath(*item["gid"].split("__"))
    design = folder / (folder.name + "_design_params.yaml")
    if digest(design) != item["design"]:
        raise ValueError("Changed design")
    (ref,) = [
        r
        for r in table(baseline)
        if r["method"] == "packet"
        and r["mask"] == "01"
        and r["damage"] == "delete_right"
        and r["half"] == "0"
    ]
    cfg = load_yaml(design)["design"]
    cfg["left"]["sleeve"]["length"]["v"] = float(ref["length"])
    cfg["left"]["sleeve"]["connect_ruffle"]["v"] = 1.0
    bounds = [b["sleeve"]["connect_ruffle"]["range"] for b in (cfg["left"], cfg)]
    upper = bounds[1][1]

    @cache
    def cut(q):
        d = deepcopy(cfg)
        d["sleeve"]["connect_ruffle"]["v"] = q
        return draft_design(item["gid"], folder, d)

    if receipt_hash(cut(1.0)) != frozen["receipt"]:
        raise ValueError("Erased receipt differs from the earlier diagnostic")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "base": digest(a.original / "protocol.json"),
            "ticks_over_95": TICKS,
            "receipt": frozen["receipt"],
            "methods": ["endpoint", "center"],
            "edit": 0.05,
        },
    )
    rows = []
    for tick in TICKS:
        q = 1.0 + (upper - 1.0) * tick / 95
        endpoint = pack_prefix("01", (1.0, q), bounds)
        center = center_wire(q, upper)
        for method, wire, value in (
            ("endpoint", endpoint, unpack_prefix(endpoint, bounds)[1]),
            ("center", center, center_decode(center, upper)),
        ):
            grades = [
                score(cut(min(upper, value + inc)), cut(min(upper, q + inc)))
                for inc in (0.0, 0.05)
            ]
            rows.append(
                {
                    "tick_over_95": tick,
                    "source": q,
                    "method": method,
                    "wire": wire[0],
                    "decoded": value,
                    "joint": int(
                        all(
                            ok and placed is not None and placed <= 3
                            for ok, _, placed in grades
                        )
                    ),
                    "repair_flat_mm": grades[0][1],
                    "edit_flat_mm": grades[1][1],
                    "repair_placed_mm": grades[0][2],
                    "edit_placed_mm": grades[1][2],
                }
            )
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "variable", "original", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
