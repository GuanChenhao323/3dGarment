"""Bound unintended panel changes in each directly executed one-sided source-edition edit."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from bound_pattern_contour_distance import edge_bounds
from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_paired_release_grading import same_panel
from test_published_single_gather_edits import atomic_table
from test_subdivision_sleeve_edits import NAMES
from test_versioned_native_programs import render

from sewable.core.pattern import load_garmentcode


def encode(v):
    return json.dumps(v, sort_keys=True, separators=(",", ":"))


def audit(gid, folder, rank):
    edition = render(gid, folder, single_side=True)
    base = edition["exact_repair"]
    orig = load_garmentcode(base)
    rows = []
    for side in ("left", "right"):
        target_doc = edition["exact_" + side]
        target = load_garmentcode(target_doc)
        if orig.panels.keys() != target.panels.keys():
            raise ValueError("Native edit changed panel set")
        changes = []
        altered = set()
        lower = upper = 0.0
        pose_same = True
        sleeve_same = True
        for name, old in orig.panels.items():
            if name in NAMES and name.startswith(side + "_"):
                continue
            a, b = [z["pattern"]["panels"][name] for z in (base, target_doc)]
            fields = {
                key
                for key in set(a) | set(b)
                if encode(a.get(key)) != encode(b.get(key)) or (key in a) != (key in b)
            }
            if not fields:
                continue
            new = target.panels[name]
            changes.append(name)
            altered.update(fields)
            sleeve_same &= name not in NAMES
            pose_same &= not bool(fields & {"translation", "rotation"})
            if not same_panel(old, new):
                raise ValueError("Unselected panel topology changed")
            for e, f in zip(old.edges, new.edges, strict=True):
                if e.kind != "arc" and np.array_equal(e.pts, f.pts):
                    continue
                lo, hi = edge_bounds(e, f, 0.025, lower)
                lower = max(lower, lo)
                upper = max(upper, hi)
        rows.append(
            {
                "rank": rank,
                "edition": edition["scipy"],
                "side": side,
                "panels_changed": len(changes),
                "panels": "|".join(sorted(changes)),
                "fields": "|".join(sorted(altered)),
                "other_sleeve_exact": int(sleeve_same),
                "placements_exact": int(pose_same),
                "flat_lower_mm": lower,
                "flat_upper_mm": upper,
            }
        )
    return rows


def run(a):
    plan = a.cohort / "protocol.json"
    a.out.mkdir(parents=True, exist_ok=True)
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "metric": "unselected panels of directly generated exact one-sided edits; changed canonical fields, pose equality and matched-edge flat Hausdorff lower/upper bounds in mm",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        result = a.out / f"r{rank:03d}.csv"
        if not result.exists():
            gid = item["gid"]
            sample = a.data.joinpath(*gid.split("__"))
            if digest(sample / (sample.name + "_design_params.yaml")) != item["design"]:
                raise ValueError("Changed native source")
            first = audit(gid, sample, rank)
            with TemporaryDirectory(dir=a.out) as tmp:
                dest = Path(tmp) / "summary.csv"
                subprocess.run(
                    [sys.executable, __file__, "edition", gid, sample, str(rank), dest],
                    env={
                        **os.environ,
                        "PYTHONPATH": str(a.overlay)
                        + os.pathsep
                        + os.environ["PYTHONPATH"],
                    },
                    check=True,
                )
                second = table(dest)
            if {r["edition"] for r in first} != {"1.15.3"} or {
                r["edition"] for r in second
            } != {"1.14.1"}:
                raise ValueError("Wrong native editions")
            atomic_table(result, first + second)
        rows.extend(table(result))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    e = sub.add_parser("edition")
    e.add_argument("gid")
    e.add_argument("sample", type=Path)
    e.add_argument("rank", type=int)
    e.add_argument("dest", type=Path)
    t = sub.add_parser("trial")
    for k in ("data", "cohort", "overlay", "out"):
        t.add_argument(k, type=Path)
    a = p.parse_args()
    if a.action == "edition":
        atomic_table(a.dest, audit(a.gid, a.sample, a.rank))
    else:
        run(a)
