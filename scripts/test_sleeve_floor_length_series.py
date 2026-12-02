"""Vary one native sleeve length and test source-floor information at fixed fullness."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from resolve_plain_sleeve_reach import bounds_score, right_front
from sewable.core.pattern import load_garmentcode


def run(dataset, study, output):
    case = read(study / "registration.json")["cases"][9]
    if case["ordinal"] != 114:
        raise ValueError("Expected the registered rank-ten design")
    gid, truth = case["gid"], case["truth"]
    folder = dataset.joinpath(*gid.split("__"))
    sid = folder.name
    design = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    length = design["sleeve"]["length"]
    rows = []
    for offset in range(-4, 13):
        value = length["v"] + offset * 0.01
        if not length["range"][0] <= value <= length["range"][1]:
            raise ValueError("Outside authored sleeve-length range")

        def draft(factor):
            return native_spec(
                gid, folder, factor, length_multiplier=value / length["v"]
            )

        plain = right_front(load_garmentcode(draft(1.0)), arm)[0]
        goal = load_garmentcode(draft(truth))
        dest = load_garmentcode(draft(1.1 * truth))
        with TemporaryDirectory(dir=study) as td:
            root = Path(td)
            incoming = root / "incoming.json"
            incoming.write_text(json.dumps(draft(1.2)))
            default = root / "default.json"
            details = edit_file(
                incoming, default, arm, truth, absolute=True, program_bounds=True
            )
            span = max(
                (
                    d["interval_mm"][1] - d["interval_mm"][0]
                    for d in details.values()
                    if d["clamped"]
                ),
                default=0.0,
            )
            trigger = span > 6.0
            at_floor = abs(plain - 50.0) <= 1e-6
            for policy in (
                "no_query",
                "always_floor",
                "source_bit",
                "rounded_measurement",
            ):
                reach = None
                if trigger:
                    if policy == "rounded_measurement":
                        reach = round(plain)
                    elif policy == "always_floor" or (
                        policy == "source_bit" and at_floor
                    ):
                        reach = 50
                cut = default
                if reach is not None:
                    cut = root / (policy + ".json")
                    edit_file(
                        incoming,
                        cut,
                        arm,
                        truth,
                        absolute=True,
                        program_bounds=True,
                        plain_reach_mm=reach,
                    )
                edited = root / (policy + "_edit.json")
                edit_file(cut, edited, arm, 1.1)
                repair_error, _, _, repair = bounds_score(read(cut), goal)
                edit_error, _, _, edit = bounds_score(read(edited), dest)
                rows.append(
                    dict(
                        offset=offset,
                        length=value,
                        plain_mm=plain,
                        span_mm=span,
                        trigger=int(trigger),
                        at_floor=int(at_floor),
                        policy=policy,
                        repair_mm=repair_error,
                        edit_mm=edit_error,
                        repair=repair,
                        edit=edit,
                        joint=repair * edit,
                    )
                )
    with output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("dataset", "study", "output"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
