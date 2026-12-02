"""Repair a GarmentCode sleeve given a 5 mm reading and plain/1.20-gather alternatives."""

import argparse
import json
import math
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import yaml
from edit_received_sleeve_fullness import edit_file
from sleeve_candidate_width import candidate_geodesics


def choose(measure_mm, plain_mm, gather_mm):
    if not all(
        x is not None and math.isfinite(x) and x > 0
        for x in (measure_mm, plain_mm, gather_mm)
    ):
        raise ValueError("Expected three finite positive sleeve widths")
    reading = 5 * math.floor(measure_mm / 5 + 0.5)
    margin = abs(reading - (plain_mm + gather_mm) / 2)
    if abs(plain_mm - gather_mm) < 1e-6 or margin < 1e-9:
        return reading, None, margin
    ratio = 1.0 if abs(reading - plain_mm) < abs(reading - gather_mm) else 1.2
    return reading, ratio, margin


def reading_radius(measure_mm, plain_mm, gather_mm):
    """Distance in raw mm to the closest input where the emitted choice can change."""
    _, ratio, _ = choose(measure_mm, plain_mm, gather_mm)
    if ratio is None:
        return 0.0
    midpoint = (plain_mm + gather_mm) / 2
    nearest_grid = 5 * round(midpoint / 5)
    if abs(midpoint - nearest_grid) < 1e-9:
        # A whole ruler bin maps to a tie. Distance to its closest endpoint.
        return max(0.0, abs(measure_mm - nearest_grid) - 2.5)
    boundary = 5 * (math.floor(midpoint / 5) + 0.5)
    return abs(measure_mm - boundary)


def receive(incoming, output, arm_mm, measure_mm, config):
    if output.exists():
        raise FileExistsError(output)
    scale = yaml.safe_load(config.read_text())["sim"]["config"]["resolution_scale"]
    with TemporaryDirectory(dir=output.parent) as temp:
        tmp = Path(temp)
        receipt, unbounded = tmp / "received.json", tmp / "plain_candidate.json"
        shutil.copyfile(incoming, receipt)
        edit_file(receipt, unbounded, arm_mm, 1.0, absolute=True)
        plain, gather = [
            candidate_geodesics(path, tmp / name, "sleeve", scale, (0.25,))[0.25]
            for name, path in (("plain", unbounded), ("gather", receipt))
        ]
        rounded, ratio, margin = choose(measure_mm, plain, gather)
        if ratio is not None:
            staged = receipt
            if ratio == 1.0:
                staged = tmp / "bounded_plain.json"
                edit_file(
                    receipt, staged, arm_mm, 1.0, absolute=True, program_bounds=True
                )
            os.link(staged, output)
    return dict(
        choice=ratio,
        reading_mm=rounded,
        plain_candidate_mm=plain,
        gather_candidate_mm=gather,
        distance_to_decision_boundary_mm=margin,
        raw_reading_radius_mm=reading_radius(measure_mm, plain, gather),
        output=str(output) if ratio is not None else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "incoming",
        type=Path,
        help="Native GarmentCode receipt made at sleeve fullness 1.20",
    )
    p.add_argument("output", type=Path, help="New native pattern file")
    p.add_argument(
        "--target-width-mm",
        type=float,
        required=True,
        help="Measured within-panel distance between the quarter points of the target's two cap-adjacent front-sleeve seams",
    )
    p.add_argument("--arm-mm", type=float, required=True)
    p.add_argument(
        "--sim-config",
        type=Path,
        required=True,
        help="GarmentCode configuration giving the native meshing resolution",
    )
    a = p.parse_args()
    print(
        json.dumps(
            receive(a.incoming, a.output, a.arm_mm, a.target_width_mm, a.sim_config),
            allow_nan=False,
        )
    )
