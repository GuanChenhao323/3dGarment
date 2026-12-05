"""Match the four-history lower bound with explicit repair and edit representatives."""

import argparse
import os
import subprocess
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from common_sleeve_edit import midpoint
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_ambiguous_native_handoff import SIDES, render, score
from test_published_single_gather_edits import atomic_table

from sewable.core.pattern import load_garmentcode


def common(a, b):
    cut = midpoint(a, load_garmentcode(b))
    if cut is None:
        return None
    for name, panel in cut["pattern"]["panels"].items():
        first, second = (v["pattern"]["panels"][name] for v in (a, b))
        if first.get("rotation") != second.get("rotation"):
            return None
        panel["translation"] = (
            (np.asarray(first["translation"]) + np.asarray(second["translation"])) / 2
        ).tolist()
    return cut


def run(a):
    plan = a.cohort / "protocol.json"
    previous = read(a.bounds / "protocol.json")
    if previous["cohort"] != digest(plan):
        raise ValueError("Wrong cohort")
    pairs = table(a.bounds / "bounds.csv")
    trials = table(a.bounds / "scores.csv")
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "bounds": digest(a.bounds / "bounds.csv"),
            "lookup": digest(a.bounds / "scores.csv"),
            "code": digest(Path(__file__)),
            "method": "try one fixed source-edition program per side, then a common native midpoint of each stage, including panel translations; no hidden edition or receipt information",
        },
    )
    rows = []
    for rank in sorted({int(x["rank"]) for x in pairs}):
        item = read(plan)["roster"][rank - 1]
        gid = item["gid"]
        folder = a.data.joinpath(*gid.split("__"))
        if digest(folder / (folder.name + "_design_params.yaml")) != item["design"]:
            raise ValueError("Changed shared program")

        @cache
        def versions(gid=gid, folder=folder):
            current = render(gid, folder)
            with TemporaryDirectory(dir=a.out) as tmp:
                dest = Path(tmp) / "old.json"
                subprocess.run(
                    [
                        sys.executable,
                        Path(__file__).with_name("test_ambiguous_native_handoff.py"),
                        "render",
                        gid,
                        folder,
                        dest,
                    ],
                    env={
                        **os.environ,
                        "PYTHONPATH": str(a.overlay)
                        + os.pathsep
                        + os.environ["PYTHONPATH"],
                    },
                    check=True,
                )
                return current, read(dest)

        pp = [r for r in pairs if int(r["rank"]) == rank]
        if any(r["conflict"] != "1" for r in pp if r["side_a"] != r["side_b"]):
            raise ValueError("Cannot sum the two side alphabets")
        for side in SIDES:
            (pair,) = [r for r in pp if r["side_a"] == r["side_b"] == side]
            bank = [
                r
                for r in trials
                if int(r["rank"]) == rank
                and r["side"] == side
                and r["receipt"] == "plain"
                and r["method"] == "lookup_side_bit"
            ]
            if len(bank) != 4 or any(
                r["matched_templates"] != "1"
                or r["selected_version"] != r["receipt_version"]
                for r in bank
            ):
                raise ValueError("Ambiguous lookup control")
            if not all(
                r["joint"] == "1" for r in bank if r["source"] == r["selected_version"]
            ):
                raise ValueError("Separate programs did not pass")
            feasible = next(
                (
                    k
                    for k in ("0", "1")
                    if all(
                        r["joint"] == "1" for r in bank if r["selected_version"] == k
                    )
                ),
                None,
            )
            lower = 1 + int(pair["conflict"])
            upper = 2
            method = "separate"
            worst = None
            if feasible is not None:
                if lower > 1:
                    raise ValueError("Conflict contradicts an explicit common program")
                method = "fixed_" + feasible
                upper = 1
            elif lower == 1:
                x, y = versions()
                checks = []
                errors = []
                for state in (side, "edit_" + side):
                    candidate = common(x[state], y[state])
                    for edition in (x, y):
                        flat, _, placed = score(candidate, edition[state])
                        checks.append(bool(flat and placed is not None and placed <= 3))
                        if placed is not None:
                            errors.append(placed)
                worst = max(errors) if errors else None
                if all(checks):
                    method = "midpoint"
                    upper = 1
            rows.append(
                {
                    "rank": rank,
                    "side": side,
                    "min_messages_lower": lower,
                    "min_messages_upper": upper,
                    "representative": method,
                    "midpoint_worst_placed_mm": worst,
                }
            )
        versions.cache_clear()
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "cohort", "bounds", "overlay", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
