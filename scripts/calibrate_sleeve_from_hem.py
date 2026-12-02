"""Test within-garment calibration of transverse sleeve widths using the distal edge."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import yaml

from certify_sleeve_width_rounding import rounded
from edit_matched_cap_intents import read
from fit_whole_sleeve_opening import opening
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from sleeve_candidate_width import PANEL
from sleeve_surface_distance import registered_patch
from test_open_sleeve_intents import BLOCKS
from test_released_sleeve_area import mesh_from
from test_transverse_sleeve_tape import (
    panel_registration,
    release_surface,
    released_task,
    releases,
    resolution,
)
from test_two_sleeve_widths import estimate


def distal(pat, arm):
    fit = opening(pat, PANEL, {"right_ftorso", "right_btorso"}, arm)
    if fit is None:
        return None
    p = pat.panels[PANEL]
    match = [
        i
        for i, ends in enumerate(p.endpoints)
        if p.edges[i].kind == "line"
        and np.all(np.abs(p.vertices[list(ends), 0] - fit["hem_x"]) < 1e-6)
    ]
    if len(match) != 1:
        return None
    i = match[0]
    raw = len(p.edges) - 1 - i if p.meta.get("reversed") else i
    return raw, p.edges[i].length(), i in fit["partners"]


def observed_hem(folder, original, received, tmp):
    observed = None
    reason = ""
    if received is None or original is None:
        reason = "unrecognized_hem"
    elif received[0] != original[0] or received[2] != original[2]:
        reason = "unmatched_hem"
    else:
        mesh = mesh_from(
            folder / (folder.name + "_specification.json"),
            tmp / "mesh",
            folder.name,
            resolution(folder.parent),
        )
        final = release_surface(folder, folder.name)
        faces, hits, _, xyz, archive = panel_registration(mesh, final)
        patch, reason = registered_patch(faces, hits, xyz, archive)
        if patch is not None:
            panel = mesh.panels[PANEL]
            ids = panel.edges[original[0]].vertex_range
            arc = lambda points: float(
                np.linalg.norm(np.diff(points[ids], axis=0), axis=1).sum()
            )
            if abs(arc(np.asarray(panel.panel_vertices) * 10) - original[1]) > 0.01:
                raise ValueError("Flat native mesh disagrees with distal paper edge")
            observed = arc(patch)
    return observed, reason


def garment(gid, folder, rank, truth, tmp, controls):
    actual, repair, grade = released_task(gid, folder, truth, tmp, program_bounds=True)
    arm = (
        10
        * yaml.safe_load(
            (folder / (folder.name + "_body_measurements.yaml")).read_text()
        )["body"]["arm_length"]
    )
    received = distal(load_garmentcode(read(repair(1.2))), arm)
    original = distal(actual, arm)
    observed, reason = observed_hem(folder, original, received, tmp)
    for step in (0, 5):
        measure = lambda x: None if x is None else rounded(x, step) if step else x
        hem = measure(observed)
        for station in ("quarter", "both"):
            ref = controls[(step, station)]
            keys = ("quarter",) if station == "quarter" else ("quarter", "half")
            target = [measure(float(ref[k + "_mm"])) for k in keys]
            lows = [float(ref[k + "_low_mm"]) for k in keys]
            highs = [float(ref[k + "_high_mm"]) for k in keys]
            for mode in ("uncorrected", "distal"):
                scale = (
                    1.0
                    if mode == "uncorrected"
                    else None if not hem or received is None else received[1] / hem
                )
                r = (
                    None
                    if scale is None
                    else estimate([v * scale for v in target], lows, highs)
                )
                first, second = grade(r)
                if mode == "uncorrected" and (
                    r is None
                    or abs(r - float(ref["choice"])) > 1e-8
                    or (first, second) != (int(ref["repair"]), int(ref["edit"]))
                ):
                    raise ValueError("Registered transverse control changed")
                yield dict(
                    rank=rank,
                    truth=truth,
                    step=step,
                    station=station,
                    method=mode,
                    received_hem_mm=received[1] if received else None,
                    original_hem_mm=original[1] if original else None,
                    draped_hem_mm=observed,
                    hem_reading_mm=hem,
                    sewn=int(original[2]) if original else None,
                    reason=reason,
                    scale=scale,
                    choice=r,
                    repair=first,
                    edit=second,
                    joint=first * second,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "control", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = []
    controls = table(a.control)
    for block, (lo, hi, n) in BLOCKS.items():
        cfg = read(a.root / (block + "_prior128") / "registration.json")
        if cfg["rank_range"] != [lo, hi]:
            raise ValueError("Changed roster")
        count = 0
        for rank, gid, folder, truth, _ in releases(cfg, a.dataset):
            ref = {
                (int(r["step"]), r["stations"]): r
                for r in controls
                if r["source"] == "geo_surface"
                and r["block"] == block
                and int(r["rank"]) == rank
            }
            if len(ref) != 6 or any(float(r["ratio"]) != truth for r in ref.values()):
                raise ValueError("Mismatched target")
            with TemporaryDirectory(dir=a.output.parent) as tmp:
                rows.extend(
                    dict(block=block, **r)
                    for r in garment(gid, folder, rank, truth, Path(tmp), ref)
                )
            count += 1
        if count != n:
            raise ValueError("Missing registered design")
    if len(rows) != 240:
        raise ValueError("Incomplete distal control")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
