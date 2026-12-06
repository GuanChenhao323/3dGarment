"""Measure one intact sewn join at authoring time and decode a native sleeve command."""

import argparse
import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, score
from test_branch_native_budget import challenge
from test_joint_native_handoff import EDITIONS, SLEEVE_SOURCE, sleeves
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode


def readings(doc):
    pat = load_garmentcode(doc)
    values = {}
    for stitch in pat.stitches:
        join = tuple(sorted((stitch.a, stitch.b)))
        # Use stitched boundaries of the left sleeve itself (the authorized length variable).
        if not all(name.startswith("left_sleeve_") for name, _ in join):
            continue
        values[join] = sum(pat.edge(address).length() for address in join) / 2
    return values


def choose_join(series):
    common = set.intersection(*(set(sample) for sample in series))
    best = None
    for key in sorted(common):
        arr = np.array([s[key] for s in series])
        sign = 1 if arr[-1] >= arr[0] else -1
        oriented = sign * arr
        if np.any(np.diff(oriented) < -1e-7):
            continue
        span = float(oriented[-1] - oriented[0])
        if best is None or span > best[0]:
            best = span, key, sign, np.maximum.accumulate(oriented)
    if best is None:
        raise ValueError("No monotone common sewn join on the calibrated sleeve")
    return best


def native_length(knots, values, target):
    if target <= values[0]:
        return knots[0]
    if target >= values[-1]:
        return knots[-1]
    i = int(np.searchsorted(values, target))
    fraction = (target - values[i - 1]) / (values[i] - values[i - 1])
    return float(knots[i - 1] + fraction * (knots[i] - knots[i - 1]))


def worker(a):
    if (
        scipy.__version__ != EDITIONS[a.ed]
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Unexpected source program or edition")
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]
    grid = np.linspace(a.lo, a.hi, 17).tolist()
    knots = grid[::4]

    @cache
    def cut(value, state):
        return draft_design(a.gid, a.folder, settings(cfg, state, value))

    descriptors = {s: choose_join([readings(cut(x, s)) for x in knots]) for s in SIDES}
    spans = [descriptors[s][0] if descriptors[s][0] > 1e-7 else 0.0 for s in SIDES]
    left = (
        int(np.clip(np.floor(32 * spans[0] / sum(spans) + 0.5), 1, 31))
        if sum(spans) > 0
        else 16
    )
    rows = []
    for method, budget in (("balanced", 16), ("proportional", left)):
        # Source and receiver share these response tables. The source observes one
        # physical seam measurement on its intact cut, the receiver only the byte.
        lib = {}
        levels = {}
        for side, count in zip(SIDES, (budget, 32 - budget), strict=True):
            _, _, _, obs = descriptors[side]
            ticks = np.linspace(obs[0], obs[-1], count) if count > 1 else [obs[0]]
            levels[side] = ticks
            for j, t in enumerate(ticks):
                label = (0 if side == "left" else budget) + j
                lib[label] = (side, native_length(knots, obs, t))
        for i, value in enumerate(challenge(a.gid, grid)):
            for side in SIDES:
                span, key, sign, obs = descriptors[side]
                current = readings(cut(value, side))
                if key not in current:
                    raise ValueError("Selected public stitch missing from source")
                measured = sign * current[key]
                j = int(np.argmin(np.abs(np.asarray(levels[side]) - measured)))
                wire = bytes([32 * a.ed + (0 if side == "left" else budget) + j])
                ed, label = divmod(wire[0], 32)
                predicted, decoded = lib[label]
                if (ed, predicted) != (a.ed, side):
                    raise ValueError("Record dispatch changed")
                grades = [
                    score(cut(decoded, s), cut(value, s))
                    for s in (side, "edit_" + side)
                ]
                rows.append(
                    {
                        "rank": a.rank,
                        "edition": ed,
                        "side": side,
                        "stratum": i,
                        "length": value,
                        "method": method,
                        "left_labels": budget,
                        "wire": wire[0],
                        "panel_a": key[0][0],
                        "edge_a": key[0][1],
                        "panel_b": key[1][0],
                        "edge_b": key[1][1],
                        "calibration_span_mm": span,
                        "outside_calibration": int(
                            measured < obs[0] - 1e-7 or measured > obs[-1] + 1e-7
                        ),
                        "decoded_length": decoded,
                        "repair_mm": grades[0][2],
                        "edit_mm": grades[1][2],
                        "joint": int(
                            all(
                                ok and mm is not None and mm <= 3
                                for ok, _, mm in grades
                            )
                        ),
                    }
                )
    atomic_table(a.output, rows)


def run(a):
    plan = a.cohort / "protocol.json"
    prior = read(a.grid / "protocol.json")
    if prior["cohort"] != digest(plan):
        raise ValueError("Different public cohort")
    rank = prior["rank"]
    item = read(plan)["roster"][rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Different public template")
    grid = sorted({float(r["length"]) for r in table(a.grid / "scores.csv")})
    if len(grid) != 17:
        raise ValueError("Different interval")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "rank": rank,
            "cohort": digest(plan),
            "interval": [grid[0], grid[-1]],
            "method": "Five evenly spaced public repair drafts per side and edition; choose monotone intraleft-sleeve stitch with largest endpoint span of mean partner length. Source measures this join on intact repair design. Compare 16:16 vs rounded proportional allocation with at least one code per side; inverse linear interpolation for native receiver. Same 16 private draws; edit targets used only for scoring.",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    rows = []
    with TemporaryDirectory(dir=a.out) as tmp:
        output = Path(tmp) / "scores.csv"
        for ed in range(2):
            env = os.environ.copy()
            if ed:
                env["PYTHONPATH"] = str(a.overlay) + os.pathsep + env["PYTHONPATH"]
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "worker",
                    gid,
                    folder,
                    str(grid[0]),
                    str(grid[-1]),
                    str(rank),
                    str(ed),
                    output,
                ],
                env=env,
                check=True,
            )
            rows.extend(table(output))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="action", required=True)
    t = sp.add_parser("trial")
    for k in ("data", "cohort", "grid", "overlay", "out"):
        t.add_argument(k, type=Path)
    w = sp.add_parser("worker")
    w.add_argument("gid")
    w.add_argument("folder", type=Path)
    w.add_argument("lo", type=float)
    w.add_argument("hi", type=float)
    w.add_argument("rank", type=int)
    w.add_argument("ed", type=int)
    w.add_argument("output", type=Path)
    a = p.parse_args()
    if a.action == "trial":
        run(a)
    else:
        worker(a)
