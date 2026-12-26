"""Reconcile relaxed witnesses with a sealed spatial grade without changing a single match."""

import csv
import sys
from collections import Counter
from pathlib import Path

from experiments.structure.audit_height_overlap import rows

MAPS = "bc3170d241661a4665bd85d1efd5ad874711c2bd12bf6e21c6939666148dd68d"
STAGES = (
    "missing",
    "assignment",
    "instruction",
    "solver",
    "own",
    "reference",
    "cut",
    "t2",
    "rematch",
    "pass",
)


def stage(raw, s):
    if not raw["valid"]:
        return "missing"
    if not raw["complete"]:
        return "assignment"
    if not s["full_rule"]:
        return "instruction"
    if not s["valid"]:
        return "solver"
    if not s["self_pass"]:
        return "own"
    if not s["directed"]:
        return "reference"
    if s["t1_fail"]:
        return "cut"
    if not s["t2"]:
        return "t2"
    if not s["stable_cut"]:
        return "rematch"
    return "pass"


def reconcile(bounds, scores):
    raw = scores["raw"]
    h, m = scores["predicted"], scores["mode"]
    a, b = h["full_rule"], m["full_rule"]
    x = a * h["self_pass"] * h["directed"]
    y = b * m["self_pass"] * m["directed"]
    actual = {
        "height": a,
        "mode": b,
        "both": a * b,
        "height_only": a * (1 - b),
        "mode_only": b * (1 - a),
        "height_length": x,
        "mode_length": y,
        "both_length": x * y,
        "height_length_only": x * (1 - y),
        "mode_length_only": y * (1 - x),
        "length_and_advantage": x * (1 - b),
    }
    for key, v in actual.items():
        if v > bounds[key]:
            raise ValueError("Geometric result outside search: " + key)
    for k, s in (("height", h), ("mode", m)):
        if s["self_pass"] != bounds[k + "_self"] or s["joint"] != int(
            stage(raw, s) == "pass"
        ):
            raise ValueError("Projection or outcome drift")
    if (
        actual["length_and_advantage"]
        and not bounds["named_gain"]
        and not bounds["extra_length"]
    ):
        raise ValueError("Missed opportunity")
    return {
        **actual,
        "complete": raw["complete"],
        "height_joint": h["joint"],
        "mode_joint": m["joint"],
        "joint_gain": h["joint"] * (1 - m["joint"]),
        "joint_loss": m["joint"] * (1 - h["joint"]),
        "verified_gain": h["verified"] * (1 - m["verified"]),
        "verified_loss": m["verified"] * (1 - h["verified"]),
        **{
            k + "_" + step: int(stage(raw, s) == step)
            for k, s in (("h", h), ("m", m))
            for step in STAGES
        },
    }


def audit(root, grade):
    archives = rows(root, "height_common_maps_v2", MAPS)
    checks = rows(root, "grade_height_programs", grade)
    support = {"all": 500, "unseen": 111, "novel": 42}
    blocks = ("all", "named_gain", "extra_length", "remaining")
    tallies = {(g, b): Counter() for g in support for b in blocks}
    keys = None
    for (before, _, spec), (after, _, current) in zip(archives, checks, strict=True):
        for key in ("height_draw", "draw_height_programs"):
            if (
                before["input"][key] != after["input"][key]
                or spec["archives"][key] != current["archives"][key]
            ):
                raise ValueError("Changed input")
        if any(
            before[k] != after[k] for k in ("rank", "group", "unseen", "novel")
        ) or any(spec[k] != current[k] for k in ("paired", "refs")):
            raise ValueError("Unpaired results")
        v = before["counts"]
        z = reconcile(v, after["scores"]["height"])
        keys = list(z)
        block = (
            "named_gain"
            if v["named_gain"]
            else "extra_length"
            if v["extra_length"]
            else "remaining"
        )
        for g in support:
            if g == "all" or before[g]:
                for b in ("all", block):
                    tallies[g, b].update(n=1, **z)
    for (g, b), c in tallies.items():
        if b == "all" and c["n"] != support[g]:
            raise ValueError("Incomplete support")
        yield {"group": g, "block": b, "n": c["n"], **{k: c[k] for k in keys}}


if __name__ == "__main__":
    records = list(audit(Path(sys.argv[1]), sys.argv[2]))
    writer = csv.DictWriter(
        sys.stdout, fieldnames=list(records[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(records)
