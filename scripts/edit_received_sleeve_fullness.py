"""Write a sleeve with specified fullness, or apply a relative change to a saved cut."""

import argparse
import json
import math
from pathlib import Path

from edit_matched_cap_intents import read
from export_repair_spec import native_edges
from fit_whole_sleeve_opening import plain_range_interval, plain_reference_interval, whole_openings
from probe_program_cap_ambiguity import canonical
from resolve_sleeve_from_drape import cad_outputs
from transfer_sleeve_witnesses import cap_edges

from sewable.core.pattern import load_garmentcode


def edit_file(
    repaired,
    output,
    arm_mm,
    factor,
    *,
    absolute=False,
    program_bounds=False,
    plain_reach_mm=None,
    plain_reach_range_mm=None,
    project_evidence=False,
    floor_tolerance_mm=1e-4,
):
    if not all(math.isfinite(x) and x > 0 for x in (arm_mm, factor)):
        raise ValueError("Expected positive finite arm length and edit factor")
    src = read(repaired)
    if plain_reach_mm is not None and plain_reach_range_mm is not None:
        raise ValueError("Supply one plain-reach observation")
    if (plain_reach_mm is not None or plain_reach_range_mm is not None) and not program_bounds:
        raise ValueError("A plain reference reach requires GarmentCode sleeve bounds")
    details = {}
    if absolute or factor != 1:
        raw = load_garmentcode(src)
        caps = list(cap_edges(canonical(raw)).values())
        if len(caps) != 4:
            raise ValueError("Expected four sleeve-cap interfaces")
        repair, edited = cad_outputs(src, arm_mm, not absolute, factor, "native")
        fallback = repair if absolute and factor == 1 else edited
        evidence = None
        if plain_reach_range_mm is not None:
            evidence = plain_range_interval(raw, caps, arm_mm, *plain_reach_range_mm, floor_tolerance_mm=floor_tolerance_mm)
        elif plain_reach_mm is not None:
            evidence = plain_reference_interval(raw, caps, arm_mm, plain_reach_mm, floor_tolerance_mm=floor_tolerance_mm)
        cut, details = whole_openings(
            raw,
            load_garmentcode(fallback),
            caps,
            arm_mm,
            plain=absolute,
            factor=factor,
            program_bounds=program_bounds,
            length_evidence=evidence,
            project_evidence=project_evidence,
            floor_tolerance_mm=floor_tolerance_mm,
        )
        src = native_edges(fallback, cut)[0]
    encoded = json.dumps(src, sort_keys=True, allow_nan=False).encode()
    with output.open("xb") as writer:
        writer.write(encoded)
    return details


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("repaired", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--arm-mm", required=True, type=float)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--factor", type=float, help="Multiply the received sleeve gathering"
    )
    action.add_argument(
        "--target-fullness",
        type=float,
        help="Set the ratio relative to the joined torso opening",
    )
    p.add_argument(
        "--garmentcode-bounds",
        action="store_true",
        help="Apply the native sleeve length and cuff bounds",
    )
    p.add_argument(
        "--plain-reach-mm",
        type=int,
        help="Rounded right-front longitudinal reach in the plain reference",
    )
    p.add_argument("--plain-reach-range-mm", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="Inclusive bounds on the right-front reach in the plain reference")
    p.add_argument("--project-evidence", action="store_true",
                   help="Project conflicting length evidence onto the feasible sleeve interval")
    a = p.parse_args()
    absolute = a.target_fullness is not None
    edit_file(
        a.repaired,
        a.output,
        a.arm_mm,
        a.target_fullness if absolute else a.factor,
        absolute=absolute,
        program_bounds=a.garmentcode_bounds,
        plain_reach_mm=a.plain_reach_mm,
        plain_reach_range_mm=a.plain_reach_range_mm,
        project_evidence=a.project_evidence,
    )
