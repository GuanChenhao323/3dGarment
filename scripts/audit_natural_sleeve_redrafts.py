"""Separate redraft disagreement from editor error at the supplied natural sleeve fullness."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import yaml
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from resolve_plain_sleeve_reach import bounds_score, table
from sewable.core.pattern import load_garmentcode
from test_open_sleeve_intents import BLOCKS
from test_transverse_sleeve_tape import released_task, releases


def compare(spec, tgt):
    result = bounds_score(spec, tgt)
    failed = []
    if result[0] > 3:
        cut = load_garmentcode(spec)
        for name, panel in cut.panels.items():
            stats = contour_bounds(
                SimpleNamespace(panels={name: panel}),
                SimpleNamespace(panels={name: tgt.panels[name]}),
            )
            if not stats["within"]:
                failed.append(name)
    return dict(
        contour_upper_mm=result[0],
        cap_error_mm=result[1],
        lost_joins=result[2],
        passed=result[3],
        failing_contours="|".join(sorted(failed)),
    )


def case(gid, folder, rank, truth, tmp, control):
    sid = folder.name
    src = folder / (sid + "_specification.json")
    actual, repair, grade = released_task(gid, folder, truth, tmp, program_bounds=True)
    if tuple(map(int, (control["repair"], control["edit"]))) != grade(truth):
        raise ValueError("The supplied coefficient no longer reproduces")
    restored = read(repair(truth))
    rerun = native_spec(gid, folder, None)
    intended = load_garmentcode(rerun)
    goal = load_garmentcode(native_spec(gid, folder, None, multiplier=1.1))
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    archived_edit = tmp / "archived_edit.json"
    edit_file(src, archived_edit, arm, 1.1)
    for name, spec, target in (
        ("native_to_release", rerun, actual),
        ("editor_to_release", restored, actual),
        ("editor_to_native", restored, intended),
        ("edited_release_to_native_edit", read(archived_edit), goal),
    ):
        yield dict(rank=rank, ratio=truth, comparison=name, **compare(spec, target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "reports", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    out = []
    for block, (lo, hi, n) in BLOCKS.items():
        cfg = read(a.root / (block + "_prior128") / "registration.json")
        if cfg["rank_range"] != [lo, hi]:
            raise ValueError("Source roster changed")
        baseline = {
            int(r["rank"]): r
            for r in table(a.reports / ("cap_open_width_" + block + ".csv"))
            if r["method"] == "supplied"
        }
        if len(baseline) != n:
            raise ValueError("Missing supplied-ratio controls")
        for rank, gid, folder, truth, _ in releases(cfg, a.dataset):
            if float(baseline[rank]["ratio"]) != truth or cfg["native"][gid][
                "declared_left_right"
            ] != [truth, truth]:
                raise ValueError("Mismatched authored fullness")
            with TemporaryDirectory(dir=a.output.parent) as tmp:
                out.extend(
                    dict(block=block, **r)
                    for r in case(gid, folder, rank, truth, Path(tmp), baseline[rank])
                )
    if len(out) != 120:
        raise ValueError("Incomplete redraft audit")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, out[0])
        w.writeheader()
        w.writerows(out)
