"""Bound digital seam-reading errors by checking every reachable six-bit label."""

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
from refine_measured_sleeve_decoder import invert
from register_paired_sleeve_bodies import load_yaml
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, score
from test_branch_native_budget import challenge
from test_joint_native_handoff import EDITIONS, SLEEVE_SOURCE, sleeves
from test_measured_seam_budget import choose_join, native_length, readings
from test_personalized_ambiguous_edits import settings
from test_published_single_gather_edits import atomic_table


def nearest(levels, value):
    return int(np.argmin(np.abs(levels - value)))


def reachable_label(levels, value, radius, plateau):
    if plateau and value <= levels[0] + radius:
        return 0
    return nearest(levels, value)


def worker(a):
    if (
        scipy.__version__ != EDITIONS[a.ed]
        or digest(Path(sleeves.__file__)) != SLEEVE_SOURCE
    ):
        raise ValueError("Changed native drafting edition")
    cfg = load_yaml(a.folder / (a.folder.name + "_design_params.yaml"))["design"]
    grid = np.linspace(a.lo, a.hi, 17).tolist()
    knots = grid[::4]

    @cache
    def cut(v, state):
        return draft_design(a.gid, a.folder, settings(cfg, state, v))

    frozen = {
        (r["side"], int(r["stratum"])): r
        for r in table(a.prior / "scores.csv")
        if int(r["edition"]) == a.ed and r["method"] == "proportional"
    }
    if len(frozen) != 32:
        raise ValueError("Expected all original proportional records")
    refined = {}
    if a.refined is not None:
        refined = {
            (r["side"], int(r["stratum"])): r
            for r in table(a.refined / "scores.csv")
            if int(r["edition"]) == a.ed
        }
        if refined.keys() != frozen.keys():
            raise ValueError("Refined decoder used different commands")

    @cache
    def observe(v, side):
        return readings(cut(v, side))

    descriptors = {s: choose_join([observe(v, s) for v in knots]) for s in SIDES}
    spans = [
        max(0.0, descriptors[s][0]) if descriptors[s][0] > 1e-7 else 0.0 for s in SIDES
    ]
    left = (
        int(np.clip(np.floor(32 * spans[0] / sum(spans) + 0.5), 1, 31))
        if sum(spans)
        else 16
    )
    results = []
    for side, count in zip(SIDES, (left, 32 - left), strict=True):
        _, key, sign, values = descriptors[side]
        levels = (
            np.linspace(values[0], values[-1], count)
            if count > 1
            else np.asarray([values[0]])
        )
        decoded = [
            invert(
                knots,
                values,
                tick,
                lambda v, sign=sign, side=side, key=key: sign * observe(v, side)[key],
            )[0]
            if refined
            else native_length(knots, values, tick)
            for tick in levels
        ]
        for i, private in enumerate(challenge(a.gid, grid)):
            prior = frozen[side, i]
            reading = sign * readings(cut(private, side))[key]
            home = nearest(levels, reading)
            if (
                left != int(prior["left_labels"])
                or private != float(prior["length"])
                or 32 * a.ed + (0 if side == "left" else left) + home
                != int(prior["wire"])
                or native_length(knots, values, levels[home])
                != float(prior["decoded_length"])
                or key
                != (
                    (prior["panel_a"], int(prior["edge_a"])),
                    (prior["panel_b"], int(prior["edge_b"])),
                )
            ):
                raise ValueError("Zero-noise encoder or decoder differs from baseline")
            if refined:
                exact = refined[side, i]
                if (
                    prior["wire"] != exact["wire"]
                    or prior["length"] != exact["length"]
                    or decoded[home] != float(exact["refined_length"])
                ):
                    raise ValueError(
                        "Refined home action differs from the paired exact trial"
                    )
                prior = exact
            # Unchanged labels retain the already-scored baseline on the same command.
            grades = {
                home: (
                    int(prior["joint"]),
                    float(prior["repair_mm"]),
                    float(prior["edit_mm"]),
                )
            }
            floor = a.floor and values[0] == values[1]
            for radius in (0.0, 0.5, 1.0, 2.0):
                lo = reachable_label(levels, reading - radius, radius, floor)
                hi = reachable_label(levels, reading + radius, radius, floor)
                codes = list(range(lo, hi + 1))
                if floor and lo == 0 and hi > 0:
                    above = np.nextafter(levels[0] + radius, np.inf)
                    first_positive = max(1, nearest(levels, above))
                    codes = [0, *range(first_positive, hi + 1)]
                for code in codes:
                    if code in grades:
                        continue
                    v = decoded[code]
                    g = [
                        score(cut(v, s), cut(private, s))
                        for s in (side, "edit_" + side)
                    ]
                    grades[code] = (
                        int(all(ok and mm is not None and mm <= 3 for ok, _, mm in g)),
                        g[0][2],
                        g[1][2],
                    )
                active = [grades[j] for j in codes]
                results.append(
                    {
                        "rank": a.rank,
                        "edition": a.ed,
                        "side": side,
                        "stratum": i,
                        "length": private,
                        "radius_mm": radius,
                        "base_label": home,
                        "first_label": lo,
                        "last_label": hi,
                        "labels": len(active),
                        "joint_all": min(v[0] for v in active),
                        "worst_repair_mm": max(
                            (v[1] for v in active if v[1] is not None), default=None
                        ),
                        "worst_edit_mm": max(
                            (v[2] for v in active if v[2] is not None), default=None
                        ),
                    }
                )
    atomic_table(a.out, results)


def run(a):
    info = read(a.prior / "protocol.json")
    plan = a.cohort / "protocol.json"
    if digest(plan) != info["cohort"]:
        raise ValueError("Different parent cohort")
    rank = info["rank"]
    item = read(plan)["roster"][rank - 1]
    gid = item["gid"]
    folder = a.data.joinpath(*gid.split("__"))
    if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed public template")
    a.out.mkdir(parents=True, exist_ok=True)
    extra = {}
    if a.refined is not None:
        source = read(a.refined / "protocol.json")
        if (
            source["source_scores"] != digest(a.prior / "scores.csv")
            or source["rank"] != rank
        ):
            raise ValueError("Refined study used another baseline")
        extra = {
            "refined_scores": digest(a.refined / "scores.csv"),
            "inverse_code": digest(
                Path(__file__).with_name("refine_measured_sleeve_decoder.py")
            ),
        }
    record_json(
        a.out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "cohort": digest(plan),
            "rank": rank,
            "scores": digest(a.prior / "scores.csv"),
            **extra,
            "verified_floor_rule": a.floor,
            "radii_mm": [0, 0.5, 1, 2],
            "rule": "Frozen proportional mean seam-length code. Compare every nearest-label cell reachable by any additive error within each radius. No change to source side, version, public calibration or test commands.",
        },
    )
    if (a.out / "scores.csv").exists():
        return
    rows = []
    with TemporaryDirectory(dir=a.out) as tmp:
        dest = Path(tmp) / "rows.csv"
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
                    str(rank),
                    str(ed),
                    a.prior,
                    dest,
                    *(["--floor"] if a.floor else []),
                    *(["--refined", a.refined] if a.refined is not None else []),
                ],
                env=env,
                check=True,
            )
            rows.extend(table(dest))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("trial")
    for k in ("data", "cohort", "prior", "overlay", "out"):
        t.add_argument(k, type=Path)
    w = sub.add_parser("worker")
    w.add_argument("gid")
    w.add_argument("folder", type=Path)
    for k in ("lo", "hi"):
        w.add_argument(k, type=float)
    for k in ("rank", "ed"):
        w.add_argument(k, type=int)
    for k in ("prior", "out"):
        w.add_argument(k, type=Path)
    for parser in (t, w):
        parser.add_argument(
            "--floor",
            action="store_true",
            help="Snap readings within the stated error of a public lower plateau to its endpoint",
        )
        parser.add_argument(
            "--refined",
            type=Path,
            help="Use calibration verified against this exact-readout study",
        )
    a = p.parse_args()
    if a.cmd == "trial":
        run(a)
    else:
        worker(a)
