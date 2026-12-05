"""Replay left-only and right-only commands on the same restored external source cuts."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from summarize_mixed_export_edits import read as table
from test_published_single_gather_edits import atomic_table, metric
from test_subdivision_sleeve_edits import NAMES, morph
from test_versioned_native_programs import render


def unchanged(cut, source, side):
    if cut is None:
        return 0, 0, 0
    names = {n for n in NAMES if n.startswith(side + "_")}

    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)

    a, b = [v["pattern"]["panels"] for v in (cut, source)]
    if set(a) != set(b):
        return 0, 0, 0
    same = {n for n in a if encode(a[n]) == encode(b[n])}
    return (
        int(set(NAMES) - names <= same),
        int(set(b) - names <= same),
        int(
            encode(cut["pattern"]["stitches"]) == encode(source["pattern"]["stitches"])
        ),
    )


def assess(a, rank, item, dest):
    gid = item["gid"]
    sample = a.data.joinpath(*gid.split("__"))
    if digest(sample / (sample.name + "_design_params.yaml")) != item["design"]:
        raise ValueError("Changed source program")
    first = render(gid, sample, single_side=True)
    subprocess.run(
        [sys.executable, __file__, "render", gid, sample, dest],
        env={
            **os.environ,
            "PYTHONPATH": str(a.overlay) + os.pathsep + os.environ["PYTHONPATH"],
        },
        check=True,
    )
    second = read(dest)
    if (
        (first["scipy"], second["scipy"]) != ("1.15.3", "1.14.1")
        or first["numpy"] != second["numpy"]
        or first["header"] != second["header"]
        or len(bytes.fromhex(first["header"])) != 2
    ):
        raise ValueError("Changed editions or packet")
    rows = []
    for donor, source in ((first, second), (second, first)):
        original = source["exact_repair"]
        candidates = {}
        for side in ("left", "right"):
            args = (
                original,
                donor["quantized_repair"],
                donor["quantized_" + side],
                "arc",
            )
            candidates[side, "all"] = morph(*args)[0]
            candidates[side, "scoped"] = morph(*args, side=side)[0]
        for side, other in (("left", "right"), ("right", "left")):
            target = source["exact_" + side]
            target_intact, target_preserves, _ = unchanged(target, original, side)
            for method, cut in (
                ("keep", original),
                ("donor_redraft", donor["quantized_" + side]),
                ("arc_all", candidates[side, "all"]),
                ("arc_scoped", candidates[side, "scoped"]),
                ("opposite_command", candidates[other, "scoped"]),
            ):
                grade = metric(cut, target)
                intact, untouched, stitches = unchanged(cut, original, side)
                rows.append(
                    {
                        "rank": rank,
                        "donor": donor["scipy"],
                        "side": side,
                        "method": method,
                        "output": int(cut is not None),
                        "paper": grade["full"],
                        "sleeve_mm": grade["sleeve_mm"],
                        "cap_mm": grade["cap_mm"],
                        "other_sleeve_exact": intact,
                        "all_untouched_exact": untouched,
                        "stitches_exact": stitches,
                        "target_other_sleeve_exact": target_intact,
                        "target_all_untouched_exact": target_preserves,
                        "joint": int(grade["full"] and untouched and stitches),
                    }
                )
    return rows


def run(a):
    a.out.mkdir(exist_ok=True, parents=True)
    plan = a.cohort / "protocol.json"
    record_json(
        a.out / "protocol.json",
        {
            "cohort": digest(plan),
            "code": digest(Path(__file__)),
            "dependencies": {
                s: digest(Path(__file__).with_name(s))
                for s in (
                    "test_subdivision_sleeve_edits.py",
                    "test_versioned_native_programs.py",
                    "audit_published_sleeve_substitutions.py",
                )
            },
            "protocol": "both single-side commands on each exact restored source edition; opposite-edition donor uses two seven-bit fullness values; direct exact source-edition edit; joint = existing 3 mm flat test plus canonical JSON equality of each unselected panel and original ordered stitches",
        },
    )
    rows = []
    for rank, item in enumerate(read(plan)["roster"], 1):
        path = a.out / f"r{rank:03d}.csv"
        if not path.exists():
            with TemporaryDirectory(dir=a.out) as tmp:
                atomic_table(path, assess(a, rank, item, Path(tmp) / "older.json"))
        rows.extend(table(path))
    atomic_table(a.out / "scores.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    r = sub.add_parser("render")
    r.add_argument("gid")
    r.add_argument("sample", type=Path)
    r.add_argument("dest", type=Path)
    t = sub.add_parser("trial")
    for k in ("data", "cohort", "overlay", "out"):
        t.add_argument(k, type=Path)
    a = p.parse_args()
    if a.action == "render":
        a.dest.write_text(json.dumps(render(a.gid, a.sample, single_side=True)))
    else:
        run(a)
