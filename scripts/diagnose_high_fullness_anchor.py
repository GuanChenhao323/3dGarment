"""Separate fullness-estimation error from edit error on the matched-material witness."""

import argparse
import csv
from pathlib import Path

import yaml
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from measure_front_edit_disagreement import file_functions
from sewable.core.pattern import load_garmentcode
from test_three_sleeve_actions import measure


def run(a):
    a.fields = a.root / "field_interior_replay"
    a.references = a.root / "references"
    gid = read(a.fields / "protocol.json")["cases"][0]
    if gid != read(a.anchor / "protocol.json")["id"]:
        raise ValueError("Different calibration garment")
    folder = a.dataset.joinpath(*gid.split("__"))
    name = folder.name
    truth = yaml.safe_load((folder / (name + "_design_params.yaml")).read_text())[
        "design"
    ]["sleeve"]["connect_ruffle"]["v"]
    scores = read(a.anchor / "scores.json")
    if len(scores) != 2 or any(abs(r["truth"] - truth) > 1e-10 for r in scores):
        raise ValueError("Different archived source coefficient")
    release = load_garmentcode(read(folder / (name + "_specification.json")))
    native = load_garmentcode(native_spec(gid, folder, truth))
    edited = load_garmentcode(native_spec(gid, folder, None, multiplier=1.1))
    outputs, _ = file_functions(a, gid)
    rows = []
    for r in scores + [dict(method="supplied", choice=truth)]:
        cuts = outputs(r["choice"])
        for task, idx, tgt in (
            ("repair", 0, release),
            ("repair_native", 0, native),
            ("edit", 1, edited),
        ):
            m = measure(cuts[idx], tgt, 1)
            b = contour_bounds(load_garmentcode(cuts[idx]), tgt)
            passed = int(bool(m["cap_and_joins"]) and b["within"])
            if task in r and r[task] != passed:
                raise ValueError("Original action grade failed replay")
            rows.append(
                dict(
                    method=r["method"],
                    choice=r["choice"],
                    task=task,
                    cap_mm=m["max_cap_error_mm"],
                    lost=m["lost_joins"],
                    contour_low_mm=b["low"],
                    contour_high_mm=b["high"],
                    passed=passed,
                )
            )
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "dataset", "anchor", "output"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
