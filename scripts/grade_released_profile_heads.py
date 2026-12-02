"""Trace width-profile and published parameter-head predictions through the same native-file editor."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path
import yaml

from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from measure_front_edit_disagreement import file_functions
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from test_three_sleeve_actions import measure


def case(a, gid, rank, head, control):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    design = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
        "design"
    ]
    truth = float(design["sleeve"]["connect_ruffle"]["v"])
    if (
        design["left"]["enable_asym"]["v"]
        or len(control) != 8
        or {float(r["truth"]) for r in control} != {truth}
    ):
        raise ValueError("Different target or control roster")
    targets = [
        load_garmentcode(read(folder / (sid + "_specification.json"))),
        load_garmentcode(native_spec(gid, folder, None, multiplier=1.1)),
    ]
    outputs, _ = file_functions(a, gid)

    @lru_cache(None)
    def details(choice):
        if choice is None:
            return {
                "repair": 0,
                "edit": 0,
                "joint": 0,
                **{
                    task + "_" + k: None
                    for task in ("repair", "edit")
                    for k in (
                        "cap_mm",
                        "lost_joins",
                        "contour_lower_mm",
                        "contour_upper_mm",
                    )
                },
            }
        result = {}
        for task, spec, target in zip(
            ("repair", "edit"), outputs(choice), targets, strict=True
        ):
            cap = measure(spec, target, 1)
            contour = contour_bounds(load_garmentcode(spec), target)
            result.update(
                {
                    task: int(cap["cap_and_joins"] and contour["within"]),
                    task + "_cap_mm": cap["max_cap_error_mm"],
                    task + "_lost_joins": cap["lost_joins"],
                    task + "_contour_lower_mm": contour["low"],
                    task + "_contour_upper_mm": contour["high"],
                }
            )
        return dict(**result, joint=result["repair"] * result["edit"])

    base = dict(cohort=a.cohort, rank=rank, truth=truth)
    for r in control:
        choice = float(r["choice"]) if r["choice"] else None
        result = details(choice)
        if any(result[k] != int(r[k]) for k in ("repair", "edit", "joint")):
            raise ValueError("Existing profile result changed")
        yield dict(**base, method=r["method"], sample="", choice=choice, **result)
    if {r["sample"] for r in head} != {"0", "1"} or len(head) != 2:
        raise ValueError("Missing independent point sample")
    for r in head:
        for method in ("direct", "calibrated"):
            choice = float(r[method]) if r[method] else None
            yield dict(
                **base,
                method="stem_" + method,
                sample=r["sample"],
                choice=choice,
                **details(choice),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "head", "control", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--cohort", required=True, choices=("original", "replication"))
    a = p.parse_args()
    a.references = a.root / "references"
    a.fields = a.root / (
        "field_interior_replay"
        if a.cohort == "original"
        else "midpoint_replication/fields"
    )
    reg = read(a.fields / "protocol.json")
    heads = [
        r for r in table(a.head) if r["cohort"] == a.cohort and r["input"] == "released"
    ]
    controls = [r for r in table(a.control) if r["cohort"] == a.cohort]
    rows = []
    for rank, gid in enumerate(reg["cases"], 1):
        rows.extend(
            case(
                a,
                gid,
                rank,
                [r for r in heads if int(r["rank"]) == rank],
                [r for r in controls if int(r["rank"]) == rank],
            )
        )
    if len(rows) != 48:
        raise ValueError("Incomplete matched baseline grades")
    with a.output.open("x", newline="") as out:
        w = csv.DictWriter(out, rows[0])
        w.writeheader()
        w.writerows(rows)
