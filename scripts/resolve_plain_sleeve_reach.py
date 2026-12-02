"""Use a second seam measurement only when the recovered plain sleeve has an ambiguous reach."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from bound_pattern_contour_distance import contour_bounds
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from fit_whole_sleeve_opening import opening
from measure_front_edit_disagreement import file_functions
from score_continuous_fullness_edits import editing_functions
from test_three_sleeve_actions import measure
from sewable.core.pattern import load_garmentcode


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def bounds_score(spec, target):
    fit = contour_bounds(load_garmentcode(spec), target)
    joins = measure(spec, target, 1.0)
    return (
        fit["high"],
        joins["max_cap_error_mm"],
        joins["lost_joins"],
        int(fit["within"] and joins["cap_and_joins"]),
    )


def right_front(pat, arm):
    name = "right_sleeve_f"
    fit = opening(pat, name, {"right_ftorso", "right_btorso"}, arm)
    if fit is None:
        return None
    panel = pat.panels[name]
    near = fit["near"]
    legs = [
        (idx, b if a == near else a)
        for idx, (a, b) in enumerate(panel.endpoints)
        if idx not in fit["edges"] and near in (a, b)
    ]
    if len(legs) != 1:
        raise ValueError("Ambiguous underarm edge")
    i, hem = legs[0]
    if (
        panel.edges[i].kind != "line"
        or abs(panel.vertices[hem, 0] - fit["hem_x"]) > 1e-6
    ):
        raise ValueError("Expected straight seam ending at cuff")
    dx, dy = np.abs(panel.vertices[near] - panel.vertices[hem])
    return float(dx), float(dy)


def design(a, gid, rows, tape, tmp):
    sid = gid.split("__")[-1]
    folder = a.dataset.joinpath(*gid.split("__"))
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    outputs, _ = file_functions(a, gid)
    _, target, _ = editing_functions(a, gid)
    receipt = tmp / "receipt.json"
    receipt.write_text(json.dumps(outputs(1.2)[0]))

    def plain(key, bounds, reach=None):
        path = tmp / (key + ".json")
        edit = tmp / (key + "_edit.json")
        info = edit_file(
            receipt,
            path,
            arm,
            1.0,
            absolute=True,
            program_bounds=bounds,
            plain_reach_mm=reach,
        )
        edit_file(path, edit, arm, 1.1)
        return (read(path), read(edit)), max(
            (d["interval_mm"][1] - d["interval_mm"][0] for d in info.values()),
            default=0.0,
        )

    legal, width = plain("legal", True)
    geom = right_front(load_garmentcode(legal[0]), arm)
    pristine = right_front(target(1.0), arm)
    for r in rows:
        truth = float(r["truth"])
        choice = float(r["choice"])
        rep = int(r["repeat"])
        t = tape[(int(r["rank"]), truth, rep)]
        request = choice == 1.0 and width > 6.0 and geom is not None
        for mode in (
            "original",
            "bounds",
            "raw_underarm",
            "corrected_underarm",
            "flat_reference",
        ):
            use = request and mode in (
                "raw_underarm",
                "corrected_underarm",
                "flat_reference",
            )
            reach = None
            missing = False
            if choice == 1.2 or mode == "original":
                specs = outputs(choice)
            else:
                specs = legal
                if use:
                    if mode == "flat_reference":
                        reach = None if pristine is None else round(pristine[0])
                    elif t["tape_mm"]:
                        length = float(t["tape_mm"])
                        if mode == "corrected_underarm":
                            length = (
                                (
                                    length
                                    - float(t["draped_low_mm"])
                                    + float(t["flat_low_mm"])
                                )
                                if t["draped_low_mm"]
                                else None
                            )
                        if length is not None and length >= geom[1]:
                            reach = max(50, round(math.sqrt(length**2 - geom[1] ** 2)))
                    if reach is not None:
                        specs, _ = plain(f"{mode}_{truth}_{rep}", True, reach)
                    else:
                        missing = True
            scores = [
                bounds_score(s, target(truth * m))
                for s, m in zip(specs, (1.0, 1.1), strict=True)
            ]
            first, second = scores
            if mode == "original" and (int(r["repair"]), int(r["edit"])) != (
                first[-1],
                second[-1],
            ):
                raise ValueError("Original decisions did not reproduce")
            yield dict(
                rank=r["rank"],
                truth=truth,
                repeat=rep,
                choice=choice,
                method=mode,
                legal_interval_mm=width,
                extra_requested=int(use),
                missing=int(missing),
                extra_mm=t["tape_mm"] if use and mode != "flat_reference" else None,
                plain_reach_mm=reach,
                repair_contour_upper_mm=first[0],
                edit_contour_upper_mm=second[0],
                repair_seam_error_mm=first[1],
                edit_seam_error_mm=second[1],
                repair_lost_joins=first[2],
                edit_lost_joins=second[2],
                repair=first[-1],
                edit=second[-1],
                joint=first[-1] * second[-1],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "decisions", "lengths", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--remaining", action="store_true")
    a = p.parse_args()
    a.references = a.root / "references"
    a.fields = a.root / "midpoint_replication/fields"
    section = read(a.fields / "protocol.json")
    ids = section["cases"]
    if a.remaining:
        views = read(a.root / "images/summary.json")
        earlier = read(a.root / "field_interior_replay/protocol.json")["cases"]
        ids = sorted(set(views) - set(ids) - set(earlier))
    cohort = "remaining" if a.remaining else "replication"
    decisions = [
        r
        for r in table(a.decisions)
        if r["source"] == "geo_surface" and r["decoder"] == "binary"
    ]
    measurements = {
        (int(r["design"]), float(r["ratio"]), int(r["repeat"])): r
        for r in table(a.lengths)
        if r["cohort"] == cohort and float(r["ratio"]) in (1.0, 1.2)
    }
    expected = {
        (rank, t, i) for rank in range(1, 5) for t in (1.0, 1.2) for i in (0, 1)
    }
    if (
        len(ids) != 4
        or len(decisions) != 16
        or set(measurements) != expected
        or {(int(r["rank"]), float(r["truth"]), int(r["repeat"])) for r in decisions}
        != expected
    ):
        raise ValueError("Incomplete paired study")
    out = []
    for rank, gid in enumerate(ids, 1):
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            out.extend(
                design(
                    a,
                    gid,
                    [r for r in decisions if int(r["rank"]) == rank],
                    measurements,
                    Path(tmp),
                )
            )
    with a.output.open("x", newline="") as f:
        writer = csv.DictWriter(f, out[0])
        writer.writeheader()
        writer.writerows(out)
