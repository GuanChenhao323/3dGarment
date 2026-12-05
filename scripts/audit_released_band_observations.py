"""Compare waistband depth readings on the untouched released sewing patterns."""

import argparse
from pathlib import Path

import numpy as np
from apply_joint_native_record import BAND, waistband_fraction
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode


def run(a):
    plan = a.cohort / "protocol.json"
    roster = read(plan)["roster"]
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "count": len(roster),
            "measurement": "unedited published native paper; public front/back waistband panel names, body and style; declared waistband width only used for grading",
            "controls": "median vertical span of two flat panel outlines (129 samples per edge); median shortest native edge of the two panels; style-aware vertical span or half total straight radial-edge length; mean of four registered side-seam edges",
        },
    )
    rows = []
    for rank, item in enumerate(roster, 1):
        folder = a.data.joinpath(*item["gid"].split("__"))
        path = folder / (folder.name + "_design_params.yaml")
        if digest(path) != item["design"]:
            raise ValueError("Changed design")
        cfg = load_yaml(path)["design"]
        style = cfg["meta"]["wb"]["v"]
        row = {
            "rank": rank,
            "style": style or "none",
            "status": "not_applicable",
            "depth_mm": None,
            "outline_error_mm": None,
            "shortest_error_mm": None,
            "style_error_mm": None,
            "seam_error_mm": None,
        }
        if style in ("StraightWB", "FittedWB"):
            spec = folder / (folder.name + "_specification.json")
            if item.get("spec") and digest(spec) != item["spec"]:
                raise ValueError("Changed registered paper")
            doc = read(spec)
            pat = load_garmentcode(doc, derive_flip=False)
            body = load_yaml(folder / (folder.name + "_body_measurements.yaml"))["body"]
            scale = 10 * body["hips_line"]
            target = cfg["waistband"]["width"]["v"] * scale
            row.update(depth_mm=target, status="missing_panels")
            if BAND.issubset(pat.panels):
                heights, shortest, by_style = [], [], []
                for name in sorted(BAND):
                    edges = pat.panels[name].edges
                    ys = [e.point(t)[1] for e in edges for t in np.linspace(0, 1, 129)]
                    heights.append(max(ys) - min(ys))
                    shortest.append(min(e.length() for e in edges))
                    by_style.append(
                        heights[-1]
                        if style == "StraightWB"
                        else sum(e.length() for e in edges if e.kind == "line") / 2
                    )
                row.update(
                    outline_error_mm=abs(np.median(heights) - target),
                    shortest_error_mm=abs(np.median(shortest) - target),
                    style_error_mm=abs(np.median(by_style) - target),
                )
                try:
                    readout = waistband_fraction(doc, cfg, body)
                except ValueError as error:
                    row["status"] = str(error)
                else:
                    row.update(
                        status="read", seam_error_mm=abs(scale * readout - target)
                    )
        rows.append(row)
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "out"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
