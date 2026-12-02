"""Test whether calibrated endpoint widths identify a usable repair when natural intent may be intermediate."""

import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from receive_sleeve_width import choose
from resolve_plain_sleeve_reach import table
from test_draped_underarm_tape import infer
from test_transverse_sleeve_tape import (
    candidate_geodesics,
    observed_lines,
    released_task,
    releases,
    resolution,
)

BLOCKS = {
    "reserve_anchor": (129, 256, 6),
    "distal_anchor": (257, 384, 6),
    "cubic_anchor": (385, 512, 7),
    "segment_order": (769, 896, 7),
    "unknown_expansion": (897, 1024, 4),
}


def calibration(path):
    rows = [
        r
        for r in table(path)
        if r["source"] == "geo_surface" and r["decoder"] == "binary"
    ]
    expected = {(i, t, j) for i in range(1, 5) for t in (1.0, 1.2) for j in (0, 1)}
    if (
        len(rows) != 16
        or {(int(r["rank"]), float(r["truth"]), int(r["repeat"])) for r in rows}
        != expected
    ):
        raise ValueError("Incomplete two-endpoint donor roster")
    radii, offsets = [], []
    for t, col in ((1.0, "low_mm"), (1.2, "high_mm")):
        subset = [r for r in rows if float(r["truth"]) == t]
        radii.append(max(abs(float(r["rounded_mm"]) - float(r[col])) for r in subset))
        offsets.append(
            median(
                mean(
                    float(r["measured_mm"]) - float(r[col])
                    for r in subset
                    if int(r["rank"]) == i
                )
                for i in range(1, 5)
            )
        )
    return radii, offsets


def options(reading, low, high, radii):
    return [
        r
        for r, w, limit in zip((1.0, 1.2), (low, high), radii, strict=True)
        if reading is not None and w is not None and abs(reading - w) <= limit
    ]


def observation_candidates(folder, src, tmp, stations):
    sid = folder.name
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    plain = tmp / "observation_candidate.json"
    edit_file(src, plain, arm, 1.0, absolute=True)
    return [
        candidate_geodesics(path, tmp / name, sid, resolution(folder.parent), stations)
        for name, path in (("plain", plain), ("keep", src))
    ]


def garment(gid, folder, rank, truth, tmp, radii, offsets):
    actual, repair, grade = released_task(gid, folder, truth, tmp, program_bounds=True)
    sid = folder.name
    src = repair(1.2)
    ends = observation_candidates(folder, src, tmp, (0.25,))
    low, high = [end[0.25] for end in ends]
    mark = observed_lines(tmp, folder, sid, actual, (0.25,), True)[0.25]
    value = mark["geo_surface"]
    reading = None if value is None else 5 * math.floor(value / 5 + 0.5)
    possible = options(reading, low, high, radii)
    forced = None if None in (value, low, high) else choose(value, low, high)[1]
    flat = infer(reading, low, high)
    adjusted = infer(
        reading,
        None if low is None else low + offsets[0],
        None if high is None else high + offsets[1],
    )
    for method, choice in (
        ("nearest", forced),
        ("compatible", possible[0] if len(possible) == 1 else None),
        ("continuous", flat),
        ("shifted_continuous", adjusted),
        ("supplied", truth),
    ):
        first, second = grade(choice)
        yield dict(
            rank=rank,
            ratio=truth,
            method=method,
            low_mm=low,
            high_mm=high,
            raw_width_mm=value,
            reading_mm=reading,
            plain_radius_mm=radii[0],
            gather_radius_mm=radii[1],
            plain_offset_mm=offsets[0],
            gather_offset_mm=offsets[1],
            compatible=len(possible),
            choice=choice,
            accepted=int(choice is not None),
            repair=first,
            edit=second,
            joint=first * second,
            plain_joint=int(all(grade(1.0))),
            keep_joint=int(all(grade(1.2))),
            missing=mark["geo_missing"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for tag in ("root", "dataset", "donors", "output"):
        p.add_argument(tag, type=Path)
    p.add_argument("--block", choices=list(BLOCKS), required=True)
    a = p.parse_args()
    radii, offsets = calibration(a.donors)
    used = set(read(a.root / "images/summary.json"))
    configs = {}
    for name, (lo, hi, n) in BLOCKS.items():
        cfg = read(a.root / (name + "_prior128") / "registration.json")
        if cfg["rank_range"] != [lo, hi]:
            raise ValueError("Different source roster")
        ids = [
            g
            for g in cfg["cases"]
            if 1 <= cfg["native"][g]["declared_left_right"][1] <= 1.2
        ]
        if len(set(ids)) != n or used.intersection(ids):
            raise ValueError("Overlapping or changed natural designs")
        used.update(ids)
        configs[name] = cfg
    out = []
    for rank, gid, folder, truth, _ in releases(configs[a.block], a.dataset):
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            out.extend(garment(gid, folder, rank, truth, Path(tmp), radii, offsets))
    if len(out) != 5 * BLOCKS[a.block][2]:
        raise ValueError("Incomplete natural measurement study")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, out[0])
        w.writeheader()
        w.writerows(out)
