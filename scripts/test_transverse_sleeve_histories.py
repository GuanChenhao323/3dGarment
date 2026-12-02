"""Test a fixed material-width mark on plain and gathered targets sharing an incoming sleeve."""

import argparse
import csv
import json
import shutil
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from assemble_routed_seam_memory import BoxMesh
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from localize_sleeve_damage import digest
from measure_front_edit_disagreement import file_functions
from scipy.spatial import cKDTree
from test_draped_underarm_tape import infer
from test_three_sleeve_actions import measure
from test_transverse_sleeve_tape import (
    candidate_geodesics,
    flat_line,
    marks_on_mesh,
    norm,
)
from trace_draped_seams import read_obj

from sewable.core.pattern import load_garmentcode


def run(a):
    images = a.root / "images/summary.json"
    views = read(images)
    a.references = a.root / "references"
    a.fields = a.root / "midpoint_replication/fields"
    protocol = read(a.fields / "protocol.json")
    if len(protocol["cases"]) != 4 or (digest(images), digest(a.config)) != (
        protocol["images"],
        protocol["config"],
    ):
        raise ValueError("Wrong second balanced cohort or cloth configuration")
    resolution = yaml.safe_load(a.config.read_text())["sim"]["config"][
        "resolution_scale"
    ]
    cases = protocol["cases"]
    if a.remaining:
        first = read(a.root / "field_interior_replay/protocol.json")
        if (
            first["images"] != protocol["images"]
            or first["config"] != protocol["config"]
            or set(first["cases"]) & set(cases)
        ):
            raise ValueError("Overlapping or changed earlier cohorts")
        cases = sorted(set(views) - set(first["cases"]) - set(cases))
        if len(cases) != 4:
            raise ValueError("Expected four untouched paired garments")
    for rank, gid in enumerate(cases, 1):
        yield from design(a, rank, gid, views[gid]["renders"], resolution)


def draped_marks(mesh, actual, path, sid, fractions, segmented):
    box, rf = read_obj(path.with_name(sid + "_boxmesh.obj"))
    final, ff = read_obj(path)
    if len(box) != len(final) or not np.array_equal(rf, ff):
        raise ValueError("Changed material connectivity")
    surface = (cKDTree(box), final, {tuple(sorted(f)) for f in rf})
    return marks_on_mesh(mesh, actual, surface, fractions, segmented)


def quarter_mark(mesh, actual, path, sid, segmented):
    return draped_marks(mesh, actual, path, sid, (0.25,), segmented)[0.25]


def contour_grader(outputs, gid, folder):
    @lru_cache(None)
    def target(val):
        return load_garmentcode(native_spec(gid, folder, val))

    @lru_cache(None)
    def grade(choice, truth):
        if choice is None:
            return 0, 0
        flags = []
        for spec, ref in zip(
            outputs(choice), (target(truth), target(truth * 1.1)), strict=True
        ):
            flags.append(
                int(
                    measure(spec, ref, 1.0)["cap_and_joins"]
                    and contour_bounds(load_garmentcode(spec), ref)["within"]
                )
            )
        return tuple(flags)

    return grade


def design(a, rank, gid, views, resolution):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    outputs, _ = file_functions(a, gid)
    low, high = [
        norm(flat_line(load_garmentcode(outputs(v)[0]), 0.25)) for v in (1.0, 1.2)
    ]
    if a.segmented_surface:
        endpoint_widths = []
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            for val in (1.0, 1.2):
                path = Path(tmp) / f"candidate-{val}.json"
                path.write_text(json.dumps(outputs(val)[0]))
                endpoint_widths.append(
                    candidate_geodesics(
                        path, Path(tmp) / str(val), sid, resolution, (0.25,)
                    )[0.25]
                )
        low, high = endpoint_widths

    grade = contour_grader(outputs, gid, folder)
    for arm, truth in (("plain", 1.0), ("gather", 1.2)):
        parent = a.references / sid / arm
        src = parent / (sid + "_specification.json")
        actual = load_garmentcode(read(src))
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            dest = Path(tmp) / src.name
            shutil.copyfile(src, dest)
            mesh = BoxMesh(str(dest), resolution)
            mesh.load()
            for repeat in range(2):
                meta = read(parent / str(repeat) / "result.json")
                stamp = meta["protocol"]
                if (gid, repeat, digest(src), digest(a.config)) != (
                    stamp["id"],
                    stamp["repeat"],
                    stamp["spec_sha256"],
                    stamp["config_sha256"],
                ):
                    raise ValueError("Changed target specification or simulator")
                cloth = meta["drape"]
                path = Path(cloth["final_mesh"])
                if digest(path) != views[arm + str(repeat)]["mesh"]:
                    raise ValueError("Changed held-out observation")
                mark = quarter_mark(mesh, actual, path, sid, a.segmented_surface)
                sources = (
                    ("geo_material", "geo_surface", "geo_chord")
                    if a.segmented_surface
                    else ("flat", "surface", "chord")
                )
                for name in sources:
                    v = mark[name]
                    reading = None if v is None else 5 * int(np.floor(v / 5 + 0.5))
                    estimate = infer(reading, low, high)
                    binary = (
                        None
                        if estimate is None or abs(estimate - 1.1) < 1e-12
                        else (1.2 if estimate > 1.1 else 1.0)
                    )
                    for decoder, choice in (
                        ("binary", binary),
                        ("continuous", estimate),
                    ):
                        first, second = grade(choice, truth)
                        yield {
                            "rank": rank,
                            "truth": truth,
                            "repeat": repeat,
                            "source": name,
                            "decoder": decoder,
                            "low_mm": low,
                            "high_mm": high,
                            "measured_mm": v,
                            "rounded_mm": reading,
                            "choice": choice,
                            "repair": first,
                            "edit": second,
                            "joint": first * second,
                            "keep_joint": int(all(grade(1.2, truth))),
                            "plain_joint": int(all(grade(1.0, truth))),
                            "supplied_joint": int(all(grade(truth, truth))),
                            "missing": mark["geo_missing"]
                            if a.segmented_surface
                            else mark["missing"],
                            "static": int(cloth["static"]),
                            "self_contacts": cloth["self_collisions"],
                            "body_contacts": cloth["body_collisions"],
                        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "config", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--segmented-surface", action="store_true")
    p.add_argument("--remaining", action="store_true")
    a = p.parse_args()
    rows = list(run(a))
    if len(rows) != 96:
        raise ValueError("Incomplete balanced replay")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
