"""Recover a prior native band height using a few bits and known operation origin."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from assets.bodies.body_params import BodyParameters
from score_repair_geometry import samples
from test_waistband_height_edits import draft, edit, fit_edit

from sewable.core.pattern import load_garmentcode


def height(spec):
    points = np.asarray(spec["pattern"]["panels"]["wb_front"]["vertices"])
    return float(np.ptp(points[:, 1]) * 1000 / spec["properties"]["units_in_meter"])


def quantize(value, unit):
    return math.floor(value / unit + 0.5 + 1e-8)


def undo_distance(observed, record, unit, modulus):
    received = quantize(observed, unit)
    difference = (record - received + modulus // 2) % modulus - modulus // 2
    return difference * unit


def metrics(out, target):
    ap, bp = out["pattern"], target["pattern"]

    def stitches(pattern):
        return sorted(json.dumps(s, sort_keys=True) for s in pattern["stitches"])

    if stitches(ap) != stitches(bp) or ap["panels"].keys() != bp["panels"].keys():
        raise ValueError("Changed stitch or panel addresses")
    a, b = load_garmentcode(out), load_garmentcode(target)
    gap = float(np.max(np.linalg.norm(samples(a) - samples(b), axis=1)))
    scale = 1000 / target["properties"]["units_in_meter"]
    shifts = []
    for name, p in ap["panels"].items():
        q = bp["panels"][name]
        rot = (np.subtract(p["rotation"], q["rotation"]) + 180) % 360 - 180
        if (
            np.max(np.abs(rot)) > 1e-8
            or a.panels[name].endpoints != b.panels[name].endpoints
            or [e.kind for e in a.panels[name].edges]
            != [e.kind for e in b.panels[name].edges]
        ):
            raise ValueError("Changed rotation or edge addresses")
        shifts.append(
            float(
                scale * np.linalg.norm(np.subtract(p["translation"], q["translation"]))
            )
        )
    return gap, max(shifts)


def pivot_correction(observed, distance, parity):
    # GarmentCode moves the positive-height pivot to integer native centimetres.
    estimated = (observed + distance) / 10
    target = math.floor(estimated)
    if parity is not None and target % 2 != parity:
        target += 1 if estimated - target >= 0.5 else -1
    return distance - 10 * (target - math.floor(observed / 10))


def run(cases, data, output, pivot=False, garment_context=False):
    roster = [
        r["id"]
        for line in cases.read_text().splitlines()
        if "targets" in (r := json.loads(line))
    ]
    if len(set(roster)) != 53 or len(roster) != 53:
        raise ValueError("Different registered waistband cohort")
    output.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    for rid in roster:
        batch, shape, sid = rid.split(":")[0].split("__")
        folder = data / batch / shape / sid
        design = yaml.safe_load((folder / (sid + "_design_params.yaml")).read_text())[
            "design"
        ]
        body = BodyParameters(str(folder / (sid + "_body_measurements.yaml")))
        old = draft(design, body, sid, 0)
        old_height = height(old)
        records = [
            ("five_bits", 1.0, 31, quantize(old_height, 1.0) % 31),
            ("six_bits", 0.5, 61, quantize(old_height, 0.5) % 61),
        ]
        for delta in (-10, -7.7, -2.3, 2.3, 7.7, 10):
            new = draft(design, body, sid, delta)
            cur = height(new)
            if abs(cur - old_height - delta) > 1e-5:
                raise ValueError("Height control did not execute the registered edit")
            estimates = {
                name: undo_distance(cur, record, step, mod)
                for name, step, mod, record in records
            }
            estimates["exact_height"] = old_height - cur
            for name, nominal in estimates.items():
                methods = (
                    ("pivot", "pivot_parity", "pivot_center", "pivot_center_parity")
                    if pivot
                    else ("constant_width", "body_skirt")
                )
                if garment_context:
                    methods = ("pivot_center_parity",)
                for method in methods:
                    distance = nominal
                    if "center" in method and name != "exact_height":
                        unit = 1.0 if name == "five_bits" else 0.5
                        distance += unit * quantize(cur, unit) - cur
                    changed = (
                        edit(new, distance)
                        if method == "constant_width"
                        else fit_edit(
                            new,
                            distance,
                            body,
                            use_skirt=True,
                            depth_evidence="trousers"
                            if garment_context
                            and "pant_f_r" in new["pattern"]["panels"]
                            else None,
                        )
                    )
                    if pivot:
                        parity = (
                            math.floor(old_height / 10) % 2
                            if method.endswith("parity")
                            else None
                        )
                        adjustment = pivot_correction(cur, distance, parity)
                        for panel in changed["pattern"]["panels"].values():
                            panel["translation"][1] += (
                                adjustment
                                * changed["properties"]["units_in_meter"]
                                / 1000
                            )
                    lost = metrics(changed, new)
                    restored = metrics(changed, old)
                    groups[delta, name, method].append(
                        (abs(distance + delta), *restored, max(lost))
                    )
    with (output / "aggregate.csv").open("x", newline="") as f:
        writer = None
        for (delta, name, method), rows in groups.items():
            height_err, outline, placement, authorized = np.array(rows).T
            overall = np.maximum(outline, placement)
            row = {
                "edit_mm": delta,
                "record": name,
                "editor": method,
                "designs": len(rows),
                "max_height_error_mm": height_err.max(),
                "max_outline_mm": outline.max(),
                "max_placement_mm": placement.max(),
                "exact_rollback": int(np.sum(overall < 1e-5)),
                "gated_both_within_halfmm": int(np.sum(overall <= 0.5 + 1e-8)),
                "gated_both_within_3mm": int(np.sum(overall <= 3 + 1e-8)),
                "always_rollback_auth_within_3mm": int(np.sum(authorized <= 3 + 1e-8)),
                "always_rollback_both_within_3mm": int(
                    np.sum(np.maximum(overall, authorized) <= 3 + 1e-8)
                ),
            }
            if writer is None:
                writer = csv.DictWriter(f, list(row))
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "data", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--pivot", action="store_true")
    cli.add_argument(
        "--garment-context",
        action="store_true",
        help="Use the four upper crotch joins when the lower garment is trousers.",
    )
    args = cli.parse_args()
    run(
        args.cases,
        args.data,
        args.output,
        args.pivot or args.garment_context,
        args.garment_context,
    )
