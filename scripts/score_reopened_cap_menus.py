"""Compare direct redrafts and a relative edit made only from a saved repair."""

import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from edit_matched_cap_intents import read
from edit_received_sleeve_fullness import edit_file
from localize_sleeve_damage import digest
from probe_cap_anchor_ambiguity import max_difference
from score_continuous_fullness_edits import editing_functions, grade_tasks
from test_three_sleeve_actions import measure

from sewable.core.pattern import load_garmentcode


def cases(reports, cohort):
    suffix = "_replication" if cohort == "replication" else ""
    with (reports / f"cap_repeat_menu_edits{suffix}.csv").open() as f:
        for r in csv.DictReader(f):
            if r["method"].startswith("five_linear_"):
                yield r
    with (reports / "cap_off_grid_menu_bound.csv").open() as f:
        for r in csv.DictReader(f):
            if r["cohort"] == cohort:
                yield dict(
                    r,
                    method="supplied" if r["supplied"] == "1" else "grid",
                    observation="",
                    probe_library="",
                )


def score_case(a, gid, entries):
    execute, target, _ = editing_functions(a, gid)
    sid = gid.split("__")[-1]
    body = a.dataset.joinpath(*gid.split("__"), sid + "_body_measurements.yaml")
    arm = 10 * yaml.safe_load(body.read_text())["body"]["arm_length"]

    @lru_cache(None)
    def reopened(value):
        repair, fingerprint = execute(value)
        with TemporaryDirectory(dir=a.output.parent) as folder:
            src, dst = (Path(folder) / name for name in ("repair.json", "edit.json"))
            src.write_bytes(
                json.dumps(repair, sort_keys=True, allow_nan=False).encode()
            )
            if digest(src) != fingerprint:
                raise ValueError("First-stage repair changed before reopening")
            edit_file(src, dst, arm, 1.1)
            return read(dst)

    @lru_cache(None)
    def compare(value, ratio):
        direct = grade_tasks(execute, target, value, ratio)
        spec = reopened(value)
        truth = target(ratio * 1.1)
        cut = load_garmentcode(spec)
        diff = max_difference(cut, truth)
        m = measure(spec, truth, 1.0)
        passed = m["cap_and_joins"] and diff <= 3
        shift = max_difference(cut, load_garmentcode(execute(value * 1.1)[0]))
        return {
            "repair": int(direct["repair"]["pass"]),
            "direct_edit": int(direct["edit"]["pass"]),
            "direct_joint": int(direct["joint"]),
            "reopened_edit": int(passed),
            "reopened_joint": int(passed and direct["repair"]["pass"]),
            "direct_boundary_mm": direct["edit"]["boundary_mm"],
            "reopened_boundary_mm": diff,
            "change_mm": shift,
            "reopened_cap_error_mm": m["max_cap_error_mm"],
            "reopened_lost_joins": m["lost_joins"],
        }

    for r in entries:
        grades = compare(float(r["choice"]), float(r["ratio"]))
        if [grades[k] for k in ("repair", "direct_edit", "direct_joint")] != [
            int(r[k]) for k in ("repair", "edit", "joint")
        ]:
            raise ValueError("Archived outcome differs")
        yield {
            **{
                k: r[k]
                for k in (
                    "design",
                    "ratio",
                    "observation",
                    "probe_library",
                    "method",
                    "choice",
                )
            },
            **grades,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "reports", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    args.references = args.root / "references"
    rows = []
    seen = set()
    for cohort, directory in (
        ("original", "field_interior_replay"),
        ("replication", "midpoint_replication/fields"),
    ):
        args.fields = args.root / directory
        ids = read(args.fields / "protocol.json")["cases"]
        if len(set(ids)) != 4 or seen.intersection(ids):
            raise ValueError("Different cohort")
        seen.update(ids)
        obs = list(cases(args.reports, cohort))
        for rank, gid in enumerate(ids, 1):
            entries = [r for r in obs if int(r["design"]) == rank]
            if len(entries) != 64:
                raise ValueError("Incomplete within-garment comparison")
            rows.extend(
                dict(cohort=cohort, **r) for r in score_case(args, gid, entries)
            )
    with args.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
