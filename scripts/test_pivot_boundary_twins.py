"""Match the incoming band and its height record across a native pivot boundary."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from test_band_height_record import (
    height,
    metrics,
    pivot_correction,
    quantize,
    undo_distance,
)
from test_waistband_height_edits import draft, fit_edit

from sewable.core.pattern import load_garmentcode, panel_point_3d


def placed_outline(spec):
    pattern = load_garmentcode(spec)
    return np.array(
        [
            panel_point_3d(panel, edge.point(t))
            for name, panel in sorted(pattern.panels.items())
            for edge in panel.edges
            for t in (0, 0.25, 0.5, 0.75)
        ]
    )


def aligned_error(first, second):
    diff = first - second
    return np.linalg.norm(diff - diff.mean(axis=0), axis=1).max()


def run(cases, data, output):
    ids = [
        r["id"]
        for line in cases.read_text().splitlines()
        if "targets" in (r := json.loads(line))
    ]
    if len(set(ids)) != 53 or len(ids) != 53:
        raise ValueError("Different native cohort")
    output.mkdir(parents=True, exist_ok=False)
    rows = defaultdict(list)
    for rid in ids:
        batch, shape, sid = rid.split(":")[0].split("__")
        folder = data / batch / shape / sid
        d = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
            "design"
        ]
        b = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
        base = height(draft(d, b, sid, 0))
        center = 10 * quantize(base, 10)
        shifts = [center + v - base for v in (-0.1, 0.1, 2.3)]
        lo, hi = d["waistband"]["width"]["range"]
        if any(
            not lo <= d["waistband"]["width"]["v"] + s / (10 * b["hips_line"]) <= hi
            for s in shifts
        ):
            raise ValueError("Boundary fixture exceeds native range")
        left, right, new = [draft(d, b, sid, s) for s in shifts]
        codes = [quantize(height(s), 0.5) % 61 for s in (left, right)]
        if codes[0] != codes[1] or abs(height(new) - center - 2.3) > 1e-8:
            raise ValueError("Different observations")
        cur = height(new)
        delta = undo_distance(cur, codes[0], 0.5, 61) + 0.5 * quantize(cur, 0.5) - cur
        outline_gap, place_gap = metrics(left, right)
        placed = [placed_outline(s) for s in (left, right)]
        centered_gap = aligned_error(*placed)
        for mode in ("height_only", "height_parity", "swapped_parity"):
            errors = []
            centered = []
            for original, reference in zip((left, right), placed, strict=True):
                parity = int(height(original) // 10) % 2
                if mode == "swapped_parity":
                    parity = 1 - parity
                correction = pivot_correction(
                    cur, delta, parity if mode != "height_only" else None
                )
                pants = "pant_f_r" in new["pattern"]["panels"]
                candidate = fit_edit(
                    new,
                    delta,
                    b,
                    use_skirt=True,
                    depth_evidence="trousers" if pants else None,
                )
                for panel in candidate["pattern"]["panels"].values():
                    panel["translation"][1] += (
                        correction * candidate["properties"]["units_in_meter"] / 1000
                    )
                errors.append(max(metrics(candidate, original)))
                centered.append(aligned_error(placed_outline(candidate), reference))
            rows[mode].append(
                (outline_gap, place_gap, *errors, centered_gap, max(centered))
            )
    with (output / "aggregate.csv").open("x", newline="") as f:
        writer = None
        for mode, results in rows.items():
            outline, place, low, high, relative_gap, relative_error = np.array(
                results
            ).T
            worst = np.maximum(low, high)
            row = {
                "arm": mode,
                "design_pairs": len(results),
                "min_target_placement_gap_mm": place.min(),
                "max_target_outline_gap_mm": outline.max(),
                "incompatible_3mm": int((np.maximum(place, outline) > 6 + 1e-8).sum()),
                "low_within_3mm": int((low <= 3 + 1e-8).sum()),
                "high_within_3mm": int((high <= 3 + 1e-8).sum()),
                "both_within_halfmm": int((worst <= 0.5 + 1e-8).sum()),
                "both_within_3mm": int((worst <= 3 + 1e-8).sum()),
                "max_error_mm": worst.max(),
                "max_translation_aligned_target_gap_mm": relative_gap.max(),
                "max_translation_aligned_action_error_mm": relative_error.max(),
                "aligned_both_within_halfmm": int((relative_error <= 0.5 + 1e-8).sum()),
            }
            if writer is None:
                writer = csv.DictWriter(f, list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("cases", "data", "output"):
        cli.add_argument(arg, type=Path)
    a = cli.parse_args()
    run(a.cases, a.data, a.output)
