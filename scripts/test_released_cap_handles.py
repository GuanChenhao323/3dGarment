"""Separate sleeve-cap endpoint and profile error on source and disjoint released designs."""

import argparse
import csv
from copy import deepcopy
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from estimate_cap_fullness_from_surface import native_spec
from export_repair_spec import native_edges
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference

from sewable.core.pattern import load_garmentcode


def caps(p):
    found = {}
    for stitch in p.stitches:
        for s, t in ((stitch.a, stitch.b), (stitch.b, stitch.a)):
            for side in ("left", "right"):
                for half in ("f", "b"):
                    if (s[0], t[0]) == (f"{side}_sleeve_{half}", f"{side}_{half}torso"):
                        if s[0] in found or p.edge(s).kind != "cubic":
                            raise ValueError("Expected a single cubic sleeve cap")
                        found[s[0]] = s
    if len(found) != 4:
        raise ValueError("Missing cap")
    return found


def frame(e):
    d = e.end - e.start
    return np.array((d, [-d[1], d[0]]))


def relative(e):
    return (np.asarray(e.pts[1:3]) - e.start) @ np.linalg.inv(frame(e))


def corrected(incoming, goal, method, bias):
    refs = caps(incoming)
    if refs != caps(goal):
        raise ValueError("Different source and replay cap indices")
    out = deepcopy(incoming)
    for name, ref in refs.items():
        e = out.edge(ref)
        target = goal.edge(ref)
        if method in ("median", "authored_handles"):
            values = (
                relative(e) + bias[name] if method == "median" else relative(target)
            )
            e.pts[1:3] = list(e.start + values @ frame(e))
        elif method in ("midpoint", "two_marks"):
            knots = np.array([0.5] if method == "midpoint" else [1 / 3, 2 / 3])
            matrix = np.stack(
                [3 * (1 - knots) ** 2 * knots, 3 * (1 - knots) * knots**2], axis=1
            )
            rhs = np.array([np.rint(target.point(t)) - e.point(t) for t in knots])
            change = np.linalg.lstsq(matrix, rhs, rcond=None)[0]
            e.pts[1:3] = list(np.asarray(e.pts[1:3]) + change)
    return out


def run(a):
    reg = read(a.registry)
    with a.scores.open() as f:
        training = {int(r["rank"]) for r in csv.DictReader(f)}
    if (
        len(training) != 7
        or len(reg["cases"]) != 18
        or set(reg["cases"]).intersection(read(a.images))
    ):
        raise ValueError("Changed evaluation roster")
    stored = []
    for rank, gid in enumerate(reg["cases"], 1):
        folder = a.dataset.joinpath(*gid.split("__"))
        path = folder / (folder.name + "_specification.json")
        design = folder / (folder.name + "_design_params.yaml")
        if (
            digest(path) != reg["native"][gid]["spec_hash"]
            or digest(design) != reg["native"][gid]["design_hash"]
        ):
            raise ValueError("Source changed")
        orig = native_spec(gid, folder, None)
        src, goal = load_garmentcode(orig), load_garmentcode(read(path))
        if caps(src) != caps(goal):
            raise ValueError("Incompatible role map")
        stored.append((rank, orig, src, goal))
    bias = {}
    for name in caps(stored[0][2]):
        bias[name] = np.median(
            [
                relative(goal.edge(caps(goal)[name]))
                - relative(src.edge(caps(src)[name]))
                for rank, _, src, goal in stored
                if rank in training
            ],
            axis=0,
        )
    for rank, orig, src, goal in stored:
        for method in (
            "original",
            "median",
            "midpoint",
            "two_marks",
            "authored_handles",
        ):
            out = corrected(src, goal, method, bias)
            encoded, error = native_edges(orig, out)
            verified = load_garmentcode(encoded)
            outline = max_difference(verified, goal)
            refs = caps(src).values()
            yield {
                "rank": rank,
                "cohort": "diagnostic" if rank in training else "held_out",
                "method": method,
                "outline_mm": outline,
                "outline_within_3mm": int(outline <= 3),
                "cap_length_error_mm": max(
                    abs(verified.edge(r).length() - goal.edge(r).length()) for r in refs
                ),
                "roundtrip_mm": error,
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("registry", "images", "dataset", "scores", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = list(run(a))
    if len(rows) != 90:
        raise ValueError("Incomplete profile ablation")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
