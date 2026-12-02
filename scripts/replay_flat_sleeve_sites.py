"""Test the flat site's public commands from receipt through the subsequent CAD edit."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from assemble_transverse_sleeve_decisions import specification_key
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from estimate_cap_fullness_from_surface import native_spec
from measure_front_edit_disagreement import file_functions
from resolve_plain_sleeve_reach import table, bounds_score
from sewable.core.pattern import load_garmentcode


def command(*parts):
    cmd = [
        sys.executable,
        str(Path(__file__).with_name("receive_flat_sleeve_sites.py")),
        *map(str, parts),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True)
    return json.loads(proc.stdout.strip().splitlines()[-1])


def design(a, rank, gid, rows, count, work):
    folder = a.dataset.joinpath(*gid.split("__"))
    sid = folder.name
    receipt = a.references / sid / "gather" / (sid + "_specification.json")
    arm = (
        10
        * yaml.safe_load((folder / (sid + "_body_measurements.yaml")).read_text())[
            "body"
        ]["arm_length"]
    )
    plan = work / "plan.json"
    info = command(
        "plan",
        receipt,
        plan,
        "--count",
        count,
        "--sim-config",
        a.config,
        "--arm-mm",
        arm,
    )
    if info != read(plan):
        raise ValueError("Written plan differs from reported plan")
    outputs, _ = file_functions(a, gid)
    if len(rows) != 5:
        raise ValueError("Expected all five intended coefficients")
    printed = "|".join(map(str, info["stations"]))
    for i, r in enumerate(rows):
        if r["sites"] != printed:
            raise ValueError("File-only receiver chose different locations")
        truth = float(r["truth"])
        readings = r["readings_mm"].split("|")
        out = work / f"repair_{i}.json"
        action = command("apply", receipt, plan, out, "--readings-mm", *readings)
        chosen = action["choice"]
        if chosen != (float(r["choice"]) if r["choice"] else None) or out.exists() != (
            chosen is not None
        ):
            raise ValueError("File-only receiver changed its decision")
        scores = [None, None]
        if chosen is not None:
            edited = work / f"edit_{i}.json"
            edit_file(out, edited, arm, 1.1)
            specs = [read(out), read(edited)]
            if any(
                specification_key(p) != specification_key(q)
                for p, q in zip(specs, outputs(chosen), strict=True)
            ):
                raise ValueError("Exported pattern differs from the registered action")
            scores = [
                bounds_score(p, load_garmentcode(native_spec(gid, folder, truth * m)))
                for p, m in zip(specs, (1.0, 1.1), strict=True)
            ]
        joint = int(all(s is not None and s[3] for s in scores))
        if joint != int(r["joint"]):
            raise ValueError("Exported CAD result failed to reproduce")
        yield dict(
            rank=rank,
            count=count,
            truth=truth,
            sites=printed,
            reading=r["readings_mm"],
            choice=chosen,
            written=int(out.exists()),
            joint=joint,
            repair_upper_mm=scores[0][0] if scores[0] else None,
            edit_upper_mm=scores[1][0] if scores[1] else None,
        )
    invalid = [max(col) + 10 for col in zip(*info["candidate_bins"], strict=True)]
    out = work / "outside.json"
    if (
        command("apply", receipt, plan, out, "--readings-mm", *invalid)["compatible"]
        or out.exists()
    ):
        raise ValueError("Unmatched measurements emitted a cut")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dataset", "config", "reports", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    a.references = a.root / "references"
    rows = []
    for cohort, field, name in (
        ("pilot", "midpoint_replication/fields", "cap_width_site_selection.csv"),
        ("original", "field_interior_replay", "cap_width_site_original.csv"),
    ):
        a.fields = a.root / field
        ids = read(a.fields / "protocol.json")["cases"]
        scores = table(a.reports / name)
        if cohort == "pilot":
            ids = ids[:2]
        for i, gid in enumerate(ids, 1):
            for n in (1, 2) if cohort == "pilot" and i == 2 else (2,):
                part = [
                    r
                    for r in scores
                    if int(r["rank"]) == i
                    and r["policy"] == f"chosen{n}"
                    and r.get("surface", "flat") == "flat"
                ]
                with TemporaryDirectory(dir=a.output.parent) as tmp:
                    rows.extend(
                        dict(cohort=cohort, **r)
                        for r in design(a, i, gid, part, n, Path(tmp))
                    )
    if len(rows) != 35:
        raise ValueError("Incomplete file replay")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
