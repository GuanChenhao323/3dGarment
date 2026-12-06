"""Test whether moving only the shared six-bit breakpoint recovers transferred edits."""

import argparse
import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import scipy
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import draft_design
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, score
from test_branch_native_budget import challenge, codec, encode
from test_joint_native_handoff import EDITIONS, SLEEVE_SOURCE, sleeves
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table


def grid_layout(rows, ed):
    group = {
        side: sorted(
            (r for r in rows if r["side"] == side and int(r["source_edition"]) == ed),
            key=lambda r: int(r["index"]),
        )
        for side in SIDES
    }
    grid = [float(r["length"]) for r in group["right"]]
    if len(grid) != 17 or grid != [float(r["length"]) for r in group["left"]]:
        raise ValueError("Incomplete calibration grid")
    for side, subset in group.items():
        first = subset[0]
        if (
            first["representative_side"],
            int(first["representative_edition"]),
            float(first["representative_length"]),
        ) != (side, ed, grid[0]):
            raise ValueError(
                "The saved leading label must execute this native response"
            )
    if len({r["label"] for r in group["left"]}) != 1:
        raise ValueError("A single left response cannot serve the shared grid")
    right = group["right"]
    stop = next(i for i, r in enumerate(right) if r["label"] != right[0]["label"])
    if stop <= 1:
        raise ValueError("Missing leading plateau")
    return grid, grid[stop - 1]


def worker(a):
    if (
        scipy.__version__ != EDITIONS[a.ed]
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Wrong drafting edition")
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]
    grid, split = grid_layout(table(a.training / "scores.csv"), a.ed)
    transferred = {
        (int(r["stratum"]), r["side"], r["method"]): r
        for r in table(a.transfer / "scores.csv")
        if int(r["edition"]) == a.ed
    }

    @cache
    def cut(v, state):
        return draft_design(a.gid, a.folder, settings(cfg, state, v))

    rows = []
    for method in ("shaped6", "joint6"):
        lib = codec(method, grid, split)
        for i, value in enumerate(challenge(a.gid, grid)):
            for side in SIDES:
                old = transferred[i, side, method]
                if float(old["length"]) != value:
                    raise ValueError("Changed holdout setting")
                wire = encode(method, lib, side, a.ed, value, split)[0]
                version, label = divmod(wire, 32)
                predicted, decoded = lib[label]
                if (version, predicted) != (a.ed, side):
                    raise ValueError("Record changed the source construction")
                grades = [
                    score(cut(decoded, k), cut(value, k))
                    for k in (side, "edit_" + side)
                ]
                success = int(
                    all(p and mm is not None and mm <= 3 for p, _, mm in grades)
                )
                rows.append(
                    {
                        "rank": a.rank,
                        "edition": a.ed,
                        "side": side,
                        "stratum": i,
                        "length": value,
                        "method": method,
                        "split": split,
                        "wire": wire,
                        "transferred_pass": old["joint"],
                        "calibrated_pass": success,
                        "repair_mm": grades[0][2],
                        "edit_mm": grades[1][2],
                    }
                )
    atomic_table(a.dest, rows)


def run(a):
    plan = a.cohort / "protocol.json"
    frozen = read(a.transfer / "protocol.json")
    prior = read(a.training / "protocol.json")
    if (
        prior["cohort"] != digest(plan)
        or frozen["training"] != digest(a.training / "scores.csv")
        or frozen["cohort"] != digest(plan)
        or "donor" not in frozen
    ):
        raise ValueError("Different registered target transfer")
    rank = prior["rank"]
    item = read(plan)["roster"][rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed public template")
    a.out.mkdir(exist_ok=True, parents=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "training": frozen["training"],
            "cohort": digest(plan),
            "rank": rank,
            "paired_transfer": digest(a.transfer / "scores.csv"),
            "calibration": "public seventeen-length grid per target edition; 16:16 and 1:31 allocations unchanged; identical private evaluation draws",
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
                    a.training,
                    a.transfer,
                    str(rank),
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
    sp = p.add_subparsers(dest="action", required=True)
    t = sp.add_parser("trial")
    for k in ("data", "cohort", "training", "transfer", "overlay", "out"):
        t.add_argument(k, type=Path)
    w = sp.add_parser("worker")
    w.add_argument("gid")
    for k in ("folder", "training", "transfer"):
        w.add_argument(k, type=Path)
    w.add_argument("rank", type=int)
    w.add_argument("ed", type=int)
    w.add_argument("dest", type=Path)
    a = p.parse_args()
    if a.action == "trial":
        run(a)
    else:
        worker(a)
