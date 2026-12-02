"""Trace two half-image estimates into saved CAD and test 3 mm compatibility."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from check_cap_reach_on_repair import score
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference
from score_continuous_fullness_edits import editing_functions

from sewable.core.pattern import load_garmentcode


def file_functions(a, gid):
    execute, target, _ = editing_functions(a, gid)
    folder = a.dataset.joinpath(*gid.split("__"))
    body = folder / (folder.name + "_body_measurements.yaml")
    arm = 10 * yaml.safe_load(body.read_text())["body"]["arm_length"]

    @lru_cache(None)
    def outputs(ratio):
        spec, stamp = execute(ratio)
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            first, second = [Path(tmp) / name for name in ("repair.json", "edit.json")]
            first.write_bytes(
                json.dumps(spec, sort_keys=True, allow_nan=False).encode()
            )
            if digest(first) != stamp:
                raise ValueError("Repair changed on disk")
            edit_file(first, second, arm, 1.1)
            return spec, read(second)

    @lru_cache(None)
    def grade(value, truth):
        specs = outputs(value)
        grades = [
            score(s, target(truth * m)) for s, m in zip(specs, (1.0, 1.1), strict=True)
        ]
        return max(g[0] for g in grades), int(all(g[1] for g in grades))

    return outputs, grade


def garment(a, gid, rows):
    outputs, grade = file_functions(a, gid)
    for r in rows:
        truth = float(r["ratio"])
        oracle_mm, oracle = grade(truth, truth)
        error, joint = grade(float(r["choice"]), truth) if r["choice"] else (None, 0)
        repair = edit = None
        if r["left"] and r["right"]:
            left, right = (outputs(float(r[k])) for k in ("left", "right"))
            repair, edit = (
                max_difference(load_garmentcode(s), load_garmentcode(t))
                for s, t in zip(left, right, strict=True)
            )
        compatible = repair is not None and max(repair, edit) <= 6.0
        yield {
            **{
                k: r[k]
                for k in (
                    "cohort",
                    "design",
                    "ratio",
                    "repeat",
                    "choice",
                    "left",
                    "right",
                    "side_gap",
                    "relative_residual",
                )
            },
            "repair_gap_mm": repair,
            "edit_gap_mm": edit,
            "accepted": int(compatible and bool(r["choice"])),
            "reopened_max_error_mm": error,
            "reopened_joint": joint,
            "supplied_max_error_mm": oracle_mm,
            "supplied_joint": oracle,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "scores", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    with a.scores.open() as f:
        evidence = [r for r in csv.DictReader(f) if r["method"] == "cross"]
    a.references = a.root / "references"
    out = []
    for cohort, directory in (
        ("original", "field_interior_replay"),
        ("replication", "midpoint_replication/fields"),
    ):
        a.fields = a.root / directory
        for rank, gid in enumerate(read(a.fields / "protocol.json")["cases"], 1):
            rows = [
                r
                for r in evidence
                if r["cohort"] == cohort and int(r["design"]) == rank
            ]
            if len({(r["ratio"], r["repeat"]) for r in rows}) != 10 or len(rows) != 10:
                raise ValueError("Incomplete half-image evidence")
            out.extend(garment(a, gid, rows))
    if len(out) != 80:
        raise ValueError("Incomplete cohort")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, out[0])
        w.writeheader()
        w.writerows(out)
