"""Test invisible waist-band rise changes on an independently registered trouser cohort."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from test_band_height_record import metrics
from test_frozen_seam_memory import sha
from test_waistband_height_edits import draft, fit_edit, independent_level
from test_waistband_saturation_twins import widths


def run(study, data, out):
    path = study / "clean.jsonl"
    protocol = json.loads((study / "protocol.json").read_text())
    if sha(path) != protocol["subsets"]["clean"]:
        raise ValueError("Different registered clean designs")
    out.mkdir(parents=True, exist_ok=False)
    panels = {f"pant_{side}_{leg}" for side in ("f", "b") for leg in ("l", "r")}
    rows = defaultdict(list)
    eligible = []
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if [r["id"] for r in records] != protocol["ids"] or len(records) != 128:
        raise ValueError("Incorrect cohort")
    for r in records:
        if not panels.issubset(
            {p["name"] for p in json.loads(r["geometry_text"])["panels"]}
        ):
            continue
        batch, shape, sid = r["id"].split(":")[0].split("__")
        folder = data / batch / shape / sid
        d = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
            "design"
        ]
        if d["meta"]["bottom"]["v"] != "Pants":
            raise ValueError("Different trouser family")
        b = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
        d["meta"]["wb"]["v"] = "StraightWB"
        d["meta"]["upper"]["v"] = None
        d["waistband"]["width"]["v"] = 0.4
        eligible.append(r["id"])
        starts = []
        for excess in (2, 14):
            expected = 1 + excess / (10 * b["hips_line"])
            rise = expected - 0.4
            lo, hi = d["pants"]["rise"]["range"]
            if not lo <= rise <= hi:
                raise ValueError("Illegal controlled rise")
            d["pants"]["rise"]["v"] = rise
            base = draft(d, b, sid, 0)
            goal = draft(d, b, sid, -10)
            starts.append(widths(base))
            inferred = independent_level(base, b, "trousers")
            for mode in ("band", "trousers"):
                predicted = fit_edit(
                    base,
                    -10,
                    b,
                    depth_evidence="trousers" if mode == "trousers" else None,
                )
                outline, place = metrics(predicted, goal)
                gap = float(np.max(abs(widths(predicted) - widths(goal))))
                rows[excess, mode].append(
                    (gap, outline, place, inferred, expected, 10 * b["hips_line"])
                )
        if not np.allclose(starts[0], starts[1], rtol=0, atol=1e-8):
            raise ValueError("Different starting band widths")
    if not eligible:
        raise ValueError("No eligible trouser cuts")
    (out / "protocol.json").write_text(
        json.dumps({"ids": eligible, "source": sha(path)}, indent=2)
    )
    with (out / "aggregate.csv").open("x", newline="") as f:
        writer = None
        for (excess, mode), values in rows.items():
            w, outline, place = map(
                np.asarray, zip(*(v[:3] for v in values), strict=True)
            )
            errs = [
                abs(level - truth) * hip
                for _, _, _, level, truth, hip in values
                if level is not None
            ]
            row = {
                "excess_mm": excess,
                "arm": mode,
                "designs": len(values),
                "rise_available": len(errs),
                "max_depth_error_mm": max(errs, default=None),
                "mean_width_error_mm": w.mean(),
                "max_outline_mm": outline.max(),
                "max_placement_mm": place.max(),
                "exact": int((np.maximum(outline, place) < 1e-5).sum()),
                "within_3mm": int((np.maximum(outline, place) <= 3 + 1e-8).sum()),
            }
            if writer is None:
                writer = csv.DictWriter(f, list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "data", "out"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    run(args.study, args.data, args.out)
