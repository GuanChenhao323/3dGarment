"""Test a six-bit native edit record on independent private lengths of a fixed garment."""

import argparse
import hashlib
import itertools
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
from probe_personalized_length_collision import canonical, observed_doc
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, score
from test_joint_native_handoff import EDITIONS, SLEEVE_SOURCE, sleeves
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_record import pack_unilateral_edit, unpack_unilateral_edit


def challenge(gid, grid):
    values = []
    for i in range(16):
        token = hashlib.sha256(f"joint-six-bit-heldout-v1:{gid}:{i}".encode()).digest()
        jitter = (int.from_bytes(token[:6], "big") + 0.5) / 2**48
        values.append(grid[0] + (grid[-1] - grid[0]) * (i + jitter) / 16)
    old = {*grid, *[(a + b) / 2 for a, b in itertools.pairwise(grid)]}
    if old.intersection(values):
        raise ValueError("Overlap with an earlier test length")
    return values


def layouts(rows, ed):
    source = [r for r in rows if int(r["source_edition"]) == ed]
    sides = {
        s: sorted((r for r in source if r["side"] == s), key=lambda r: int(r["index"]))
        for s in SIDES
    }
    grid = [float(r["length"]) for r in sides["right"]]
    if (
        len(grid) != 17
        or grid != [float(r["length"]) for r in sides["left"]]
        or len({r["response"] for r in sides["left"]}) != 1
    ):
        raise ValueError(
            "The one-cell left branch requires a constant observed public response"
        )
    split = (
        next(
            i
            for i, r in enumerate(sides["right"])
            if r["label"] != sides["right"][0]["label"]
        )
        - 1
    )
    if not 0 < split < len(grid) - 1:
        raise ValueError("Missing initial constant-label interval")
    return grid, grid[split]


def codec(method, grid, split):
    # The codebook is determined from public training outcomes alone.
    lo, hi = grid[0], grid[-1]
    if method == "uniform6":
        return [(side, float(v)) for side in SIDES for v in np.linspace(lo, hi, 16)]
    cells = 15 if method == "shaped6" else 30
    active = [split + (i + 0.5) * (hi - split) / cells for i in range(cells)]
    left = [lo] * 16 if method == "shaped6" else [lo]
    return [("left", n) for n in left] + [("right", n) for n in [lo, *active]]


def encode(method, library, side, ed, v, split):
    idx = [i for i, (s, _) in enumerate(library) if s == side]
    if method != "uniform6" and (side == "left" or v <= split):
        label = idx[0]
    else:
        pool = idx if method == "uniform6" else idx[1:]
        label = min(pool, key=lambda i: abs(library[i][1] - v))
    return bytes([32 * ed + label])


def worker(a):
    if (
        scipy.__version__ != EDITIONS[a.ed]
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Wrong native edition")
    rows = table(a.training / "scores.csv")
    if a.transfer_from is None:
        grid, split = layouts(rows, a.ed)
    else:
        donor, start = layouts(table(a.transfer_from / "scores.csv"), a.ed)
        grid = sorted({float(r["length"]) for r in rows})
        if len(grid) != 17:
            raise ValueError("Expected the registered target length interval")
        fraction = (start - donor[0]) / (donor[-1] - donor[0])
        split = grid[0] + fraction * (grid[-1] - grid[0])
    values = challenge(a.gid, grid)
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]
    bounds = cfg["left"]["sleeve"]["length"]["range"]

    @cache
    def draft(v, state):
        return draft_design(a.gid, a.folder, settings(cfg, state, v))

    if a.ed == 1:
        receipt = canonical(observed_doc(draft(grid[0], "both"), True))
        if any(
            canonical(observed_doc(draft(v, "both"), True)) != receipt for v in values
        ):
            raise ValueError("A held-out length changes the original incoming paper")
    out = []
    for method in ("uniform6", "shaped6", "joint6", "uniform8"):
        if method != "uniform8":
            library = codec(method, grid, split)
            if len(library) != 32:
                raise ValueError("The source edition must fit in five remaining bits")
        for i, v in enumerate(values):
            for side in SIDES:
                if method == "uniform8":
                    byte = pack_unilateral_edit(side, a.ed, v, bounds)
                    pred, ed, decoded = unpack_unilateral_edit(byte, bounds)
                else:
                    byte = encode(method, library, side, a.ed, v, split)
                    ed, label = divmod(int.from_bytes(byte, "big"), 32)
                    pred, decoded = library[label]
                if (ed, pred) != (a.ed, side):
                    raise ValueError("Source record did not round-trip")
                repair, edit = (
                    score(draft(decoded, s), draft(v, s))
                    for s in (side, "edit_" + side)
                )
                joint = int(
                    all(o and mm is not None and mm <= 3 for o, _, mm in (repair, edit))
                )
                out.append(
                    {
                        "stratum": i,
                        "length": v,
                        "edition": ed,
                        "side": side,
                        "method": method,
                        "payload_bits": 8 if method == "uniform8" else 6,
                        "wire": byte[0],
                        "decoded_length": decoded,
                        "repair_mm": repair[2],
                        "edit_mm": edit[2],
                        "joint": joint,
                    }
                )
    atomic_table(a.output, out)


def run(a):
    plan = a.cohort / "protocol.json"
    old = read(a.training / "protocol.json")
    if old["cohort"] != digest(plan) or (a.transfer_from is None and old["rank"] != 5):
        raise ValueError("Different public training case")
    extra = {}
    if a.transfer_from is not None:
        donor = read(a.transfer_from / "protocol.json")
        if donor["rank"] != 5 or a.transfer_from.resolve() == a.training.resolve():
            raise ValueError("Expected a distinct rank-five donor")
        extra["donor"] = digest(a.transfer_from / "scores.csv")
        extra["transfer"] = (
            "Fixed branch budgets and normalized prefix from donor, only compatible interval endpoints from target"
        )
    item = read(plan)["roster"][old["rank"] - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed public template")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            **extra,
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "training": digest(a.training / "scores.csv"),
            "draw": "16 independently seeded, equally stratified private lengths; all source editions and sides; old incoming file rechecked at each setting",
            "controls": "six bits: equal uniform on observed full interval, equal-budget prefix-aware on each side, pooled prefix-aware; eight bits uniform on public legal interval. All occupy one byte individually.",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    result = []
    with TemporaryDirectory(dir=a.out) as tmp:
        f = Path(tmp) / "scores.csv"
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
                    str(ed),
                    f,
                    *(["--transfer-from", a.transfer_from] if a.transfer_from else []),
                ],
                env=env,
                check=True,
            )
            result.extend(table(f))
    atomic_table(a.out / "scores.csv", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sp = p.add_subparsers(dest="action", required=True)
    a = sp.add_parser("trial")
    for n in ("data", "cohort", "training", "overlay", "out"):
        a.add_argument(n, type=Path)
    a.add_argument("--transfer-from", type=Path)
    a = sp.add_parser("worker")
    a.add_argument("gid")
    a.add_argument("folder", type=Path)
    a.add_argument("training", type=Path)
    a.add_argument("ed", type=int)
    a.add_argument("output", type=Path)
    a.add_argument("--transfer-from", type=Path)
    args = p.parse_args()
    if args.action == "trial":
        run(args)
    else:
        worker(args)
