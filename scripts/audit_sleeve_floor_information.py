"""Compare all six control receipts and bound incompatible follow-up contours."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import yaml
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from probe_program_cap_ambiguity import canonical
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode


def ordered(spec):
    pattern = spec["pattern"]
    return {
        **spec,
        "pattern": {
            **pattern,
            "stitches": sorted(
                pattern["stitches"], key=lambda s: json.dumps(s, sort_keys=True)
            ),
        },
    }


def run(dataset, study, series, out):
    case = read(study / "registration.json")["cases"][9]
    assert case["ordinal"] == 114
    gid = case["gid"]
    folder = dataset.joinpath(*gid.split("__"))
    length = yaml.safe_load(
        (folder / (folder.name + "_design_params.yaml")).read_text()
    )["design"]["sleeve"]["length"]["v"]
    data = []
    for row in table(series):
        if row["policy"] != "no_query":
            continue
        k = float(row["length"]) / length
        received = ordered(native_spec(gid, folder, 1.2, length_multiplier=k))
        repair, edit = [
            load_garmentcode(
                native_spec(gid, folder, r * case["truth"], length_multiplier=k)
            )
            for r in (1.0, 1.1)
        ]
        data.append(
            (
                float(row["plain_mm"]),
                bool(int(row["at_floor"])),
                received,
                canonical(load_garmentcode(received)),
                repair,
                edit,
            )
        )
    if len(data) != 6:
        raise ValueError("Incomplete reach interventions")
    result = []
    for a, b in combinations(data, 2):
        stats = {}
        for name, idx in (("repair", 4), ("edit", 5)):
            bound = contour_bounds(a[idx], b[idx])
            stats[name + "_separation_lo_mm"] = bound["low"]
            stats[name + "_separation_hi_mm"] = bound["high"]
        result.append(
            dict(
                first_plain_mm=a[0],
                second_plain_mm=b[0],
                same_floor_bit=int(a[1] == b[1]),
                same_native_receipt=int(a[2] == b[2]),
                same_serialized_geometry=int(a[3] == b[3]),
                **stats,
            )
        )
    with out.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dataset", "study", "series", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
