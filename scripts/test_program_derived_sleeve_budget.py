"""Derive a six-bit split from public sleeve-length floors before observing edit outcomes."""

import argparse
import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import scipy
from derive_native_length_plateau import SLEEVE_SOURCE, compatible_interval
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, score
from test_branch_native_budget import challenge, codec, encode
from test_joint_native_handoff import EDITIONS, sleeves
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table


def worker(a):
    if (
        scipy.__version__ != EDITIONS[a.ed]
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Wrong drafting edition")
    # The transfer test supplies only interval endpoints and public design/body.
    grid = [a.lo + (a.hi - a.lo) * i / 16 for i in range(17)]
    grid[-1] = a.hi
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]
    cfg["left"]["sleeve"]["length"]["v"] = a.lo

    @cache
    def cut(v, state):
        return draft_design(a.gid, a.folder, settings(cfg, state, v))

    spans = {}
    drafts = 0
    for s in ("left", "edit_left", "right", "edit_right"):
        doc = cut(a.lo, s)
        matches, used = compatible_interval(a.gid, a.folder, cfg, doc, s)
        drafts += 1 + used
        spans[s] = matches

    # The floor helper tests equality of native documents at the inset endpoints
    # and middle. A missing or partial match never triggers a pooled allocation.
    def starts(span):
        return len(span) == 3 and span[0] <= a.lo + 1e-12

    left = all(
        starts(spans[s]) and spans[s][-1] >= a.hi - 1e-12 for s in ("left", "edit_left")
    )
    right = all(starts(spans[s]) for s in ("right", "edit_right"))
    split = min(spans[s][-1] for s in ("right", "edit_right")) if right else a.lo
    pooled = left and right and a.lo < split < a.hi
    mode = "joint6" if pooled else "uniform6"
    library = codec(mode, grid, split)
    rows = []
    for i, v in enumerate(challenge(a.gid, grid)):
        for side in SIDES:
            wire = encode(mode, library, side, a.ed, v, split)[0]
            ed, label = divmod(wire, 32)
            pred, decoded = library[label]
            if (ed, pred) != (a.ed, side):
                raise ValueError("Different source action")
            grades = [score(cut(decoded, s), cut(v, s)) for s in (side, "edit_" + side)]
            rows.append(
                {
                    "edition": ed,
                    "stratum": i,
                    "side": side,
                    "length": v,
                    "mode": mode,
                    "wire": wire,
                    "decoded_length": decoded,
                    "split": split,
                    "left_covered": int(left),
                    "right_verified": int(right),
                    "calibration_drafts": drafts,
                    "repair_mm": grades[0][2],
                    "edit_mm": grades[1][2],
                    "joint": int(
                        all(ok and mm is not None and mm <= 3 for ok, _, mm in grades)
                    ),
                }
            )
    atomic_table(a.dest, rows)


def run(a):
    plan = a.cohort / "protocol.json"
    base = read(a.grid / "protocol.json")
    if base["cohort"] != digest(plan):
        raise ValueError("Different public roster")
    endpoints = sorted({float(r["length"]) for r in table(a.grid / "scores.csv")})
    if len(endpoints) != 17:
        raise ValueError("Different public interval")
    gid = read(plan)["roster"][base["rank"] - 1]["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if (
        digest(folder / (folder.name + "_design_params.yaml"))
        != read(plan)["roster"][base["rank"] - 1]["design"]
    ):
        raise ValueError("Different template")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "rank": base["rank"],
            "interval": [endpoints[0], endpoints[-1]],
            "rule": "both left stages must cover interval, both right stages must verify leading plateau; choose shorter right span. Otherwise use uniform six-bit interval coding. No target scores for calibration.",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    rows = []
    with TemporaryDirectory(dir=a.out) as tmp:
        dest = Path(tmp) / "scores.csv"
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
                    str(endpoints[0]),
                    str(endpoints[-1]),
                    str(ed),
                    dest,
                ],
                env=env,
                check=True,
            )
            rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    t = sub.add_parser("trial")
    for k in ("data", "cohort", "grid", "overlay", "out"):
        t.add_argument(k, type=Path)
    w = sub.add_parser("worker")
    w.add_argument("gid")
    w.add_argument("folder", type=Path)
    w.add_argument("lo", type=float)
    w.add_argument("hi", type=float)
    w.add_argument("ed", type=int)
    w.add_argument("dest", type=Path)
    a = p.parse_args()
    if a.action == "trial":
        run(a)
    else:
        worker(a)
