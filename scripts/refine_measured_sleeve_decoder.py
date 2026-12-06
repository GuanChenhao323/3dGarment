"""Reconstruct each public measurement tick by validating its native inverse."""

import argparse
import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import scipy
from test_measured_seam_budget import (
    EDITIONS,
    SIDES,
    SLEEVE_SOURCE,
    atomic_table,
    choose_join,
    digest,
    draft_design,
    load_yaml,
    native_length,
    read,
    readings,
    record_json,
    score,
    settings,
    sleeves,
    table,
)


def invert(xs, ys, tick, observe):
    initial = native_length(xs, ys, tick)
    val = observe(initial)
    if abs(val - tick) <= 0.01:
        return initial, abs(val - tick)
    i = int(np.searchsorted(ys, tick))
    if i <= 0 or i >= len(ys):
        raise ValueError("An endpoint failed its own calibration")
    l, r = xs[i - 1], xs[i]
    a, b = ys[i - 1], ys[i]
    candidate = initial
    best = (abs(val - tick), initial)
    for _ in range(16):
        if val < tick:
            l, a = candidate, val
        else:
            r, b = candidate, val
        candidate = float(l + (r - l) * np.clip((tick - a) / (b - a), 0.1, 0.9))
        val = observe(candidate)
        best = min(best, (abs(val - tick), candidate))
        if best[0] <= 0.01:
            break
    return best[1], best[0]


def worker(a):
    if (
        scipy.__version__ != EDITIONS[a.ed]
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Changed program")
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]

    @cache
    def cut(v, state):
        return draft_design(a.gid, a.folder, settings(cfg, state, v))

    @cache
    def obs(v, side):
        return readings(cut(v, side))

    knots = np.linspace(a.lo, a.hi, 17).tolist()[::4]
    descriptors = {s: choose_join([obs(v, s) for v in knots]) for s in SIDES}
    spans = [d[0] if d[0] > 1e-7 else 0.0 for d in (descriptors[s] for s in SIDES)]
    left = (
        int(np.clip(np.floor(32 * spans[0] / sum(spans) + 0.5), 1, 31))
        if sum(spans)
        else 16
    )
    library = {}
    for side, count in zip(SIDES, (left, 32 - left), strict=True):
        _, key, sign, ys = descriptors[side]
        for j, tick in enumerate(np.linspace(ys[0], ys[-1], count)):
            orig = native_length(knots, ys, tick)
            v, err = invert(
                knots, ys, tick, lambda x, k=key, s=side, d=sign: d * obs(x, s)[k]
            )
            wire = 32 * a.ed + (0 if side == "left" else left) + j
            library[wire] = side, orig, v, err
    cost = obs.cache_info().currsize
    rows = []
    for r in table(a.prior / "scores.csv"):
        if r["method"] != "proportional" or int(r["edition"]) != a.ed:
            continue
        side, original, value, residual = library[int(r["wire"])]
        if (
            side != r["side"]
            or original != float(r["decoded_length"])
            or int(r["left_labels"]) != left
        ):
            raise ValueError("Changed baseline codebook")
        private = float(r["length"])
        grades = [
            score(cut(value, state), cut(private, state))
            for state in (side, "edit_" + side)
        ]
        rows.append(
            {
                "edition": a.ed,
                "stratum": r["stratum"],
                "side": side,
                "wire": r["wire"],
                "length": private,
                "original_length": original,
                "refined_length": value,
                "readout_residual_mm": residual,
                "public_drafts": cost,
                "max_table_residual_mm": max(e[3] for e in library.values()),
                "before": r["joint"],
                "joint": int(
                    all(ok and mm is not None and mm <= 3 for ok, _, mm in grades)
                ),
                "repair_mm": grades[0][2],
                "edit_mm": grades[1][2],
            }
        )
    if len(rows) != 32:
        raise ValueError("Incomplete edition")
    atomic_table(a.out, rows)


def run(a):
    info = read(a.prior / "protocol.json")
    if digest(a.cohort / "protocol.json") != info["cohort"]:
        raise ValueError("Different source roster")
    item = read(a.cohort / "protocol.json")["roster"][info["rank"] - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed template")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source_scores": digest(a.prior / "scores.csv"),
            "rank": info["rank"],
            "rule": "Keep all original proportional labels. Redraft each tick with the five-point inverse and refine its bracket if the observed mean join misses the requested tick by more than 0.01 mm; up to 16 safeguarded secant steps, retain best. No private test settings or edited targets for calibration.",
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
                    *map(str, info["interval"]),
                    str(ed),
                    a.prior,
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
    for name in ("data", "cohort", "prior", "overlay", "out"):
        t.add_argument(name, type=Path)
    w = sub.add_parser("worker")
    w.add_argument("gid")
    w.add_argument("folder", type=Path)
    for name in ("lo", "hi"):
        w.add_argument(name, type=float)
    w.add_argument("ed", type=int)
    w.add_argument("prior", type=Path)
    w.add_argument("out", type=Path)
    a = p.parse_args()
    if a.action == "trial":
        run(a)
    else:
        worker(a)
