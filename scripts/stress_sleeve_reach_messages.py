"""Stress the fixed one- and two-bit answers among exactly equal received full patterns."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
import yaml
from audit_sleeve_floor_information import ordered
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from resolve_plain_sleeve_reach import bounds_score, right_front, table
from sewable.core.pattern import load_garmentcode
from test_adaptive_plain_reach import bisect_range


def run(dataset, study, series, out):
    rows = [r for r in table(series) if r["policy"] == "no_query"]
    points = {round(float(r["plain_mm"])): float(r["length"]) for r in rows}
    c = read(study / "registration.json")["cases"][9]
    if c["ordinal"] != 114 or set(points) != {50, 52, 54, 56, 58, 60}:
        raise ValueError("Different source controls")
    gid, q = c["gid"], c["truth"]
    folder = dataset.joinpath(*gid.split("__"))
    sid = folder.name
    design = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    orig = design["sleeve"]["length"]
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )

    def draft(k, factor):
        if not orig["range"][0] <= k <= orig["range"][1]:
            raise ValueError("Outside legal length range")
        return native_spec(gid, folder, factor, length_multiplier=k / orig["v"])

    shared = ordered(draft(points[56], 1.2))
    result = []
    with TemporaryDirectory(dir=study) as td:
        work = Path(td)
        src = work / "received.json"
        src.write_text(json.dumps(shared))
        details = edit_file(
            src, work / "plain.json", arm, 1.0, absolute=True, program_bounds=True
        )
        interval = details["right_sleeve_f"]["interval_mm"]

        @lru_cache(None)
        def prediction(bits, code, bounds):
            kwargs = dict(plain_reach_range_mm=bounds) if bounds is not None else {}
            cut = work / f"cut_{bits}_{code}.json"
            edit = work / f"edit_{bits}_{code}.json"
            edit_file(src, cut, arm, q, absolute=True, program_bounds=True, **kwargs)
            edit_file(cut, edit, arm, 1.1)
            return read(cut), read(edit)

        for i in range(57):
            nominal = 50 + i / 4
            k = points[52] + (nominal - 52) * (points[60] - points[52]) / 8
            same = ordered(draft(k, 1.2)) == shared
            if not same:
                result.append(
                    dict(
                        nominal_mm=nominal,
                        length=k,
                        same=0,
                        plain_mm=None,
                        bits=None,
                        code=None,
                        repair_mm=None,
                        edit_mm=None,
                        joint=None,
                    )
                )
                continue
            plain = right_front(load_garmentcode(draft(k, 1.0)), arm)[0]
            target = load_garmentcode(draft(k, q))
            future = load_garmentcode(draft(k, 1.1 * q))
            for bits in (0, 1, 2):
                bounds, code = bisect_range(interval, plain, bits)
                cut, edit = prediction(bits, code, bounds if bits else None)
                er, _, _, ok = bounds_score(cut, target)
                ee, _, _, next_ok = bounds_score(edit, future)
                result.append(
                    dict(
                        nominal_mm=nominal,
                        length=k,
                        same=1,
                        plain_mm=plain,
                        bits=bits,
                        code=code,
                        repair_mm=er,
                        edit_mm=ee,
                        joint=ok * next_ok,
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
