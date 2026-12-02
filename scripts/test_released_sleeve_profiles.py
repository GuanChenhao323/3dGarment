"""Test seven-station continuous fullness estimation and reproduce the prior transverse controls."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_sleeve_width_profiles import SITES, center
from edit_matched_cap_intents import read
from resolve_plain_sleeve_reach import table
from sleeve_query_geometry import rounded
from test_open_sleeve_intents import BLOCKS, observation_candidates
from test_sewn_hem_reference import HOLDOUT
from test_transverse_sleeve_tape import observed_lines, released_task, releases
from test_two_sleeve_widths import estimate


def series(values):
    return "|".join("" if v is None else str(v) for v in values)


def compatible(v, previous):
    return (
        v is None
        if previous == ""
        else v is not None
        and math.isclose(v, float(previous), rel_tol=1e-9, abs_tol=1e-6)
    )


def check_control(v, rep, edit, row, bounds):
    if not compatible(v, row["choice"]):
        raise ValueError("Previous width estimate changed")
    if bounds and (rep, edit) != (int(row["repair"]), int(row["edit"])):
        raise ValueError("Previously graded CAD outcome changed")


def garment(gid, folder, truth, work, controls, holdout):
    actual, repair, grade = released_task(gid, folder, truth, work, program_bounds=True)
    ends = observation_candidates(folder, repair(1.2), work, SITES)
    obs = observed_lines(work, folder, folder.name, actual, SITES, True)
    for space in ("geo_flat", "geo_surface"):
        for step in (0, 5):
            raw = [obs[s][space] for s in SITES]
            values = [rounded(v, step) if step and v is not None else v for v in raw]
            low, high = ([end[s] for s in SITES] for end in ends)
            if not holdout:
                r = controls[(space, step, "quarter")]
                for v, col in (
                    (raw[1], "quarter_mm"),
                    (raw[3], "half_mm"),
                    (low[1], "quarter_low_mm"),
                    (high[1], "quarter_high_mm"),
                    (low[3], "half_low_mm"),
                    (high[3], "half_high_mm"),
                ):
                    if not compatible(v, r[col]):
                        raise ValueError(
                            "Existing station coordinates failed to reproduce"
                        )
            for method, indices in (
                ("proximal", (0,)),
                ("quarter", (1,)),
                ("both", (1, 3)),
                ("absolute", range(7)),
                ("shape", range(7)),
            ):
                vectors = [[v[i] for i in indices] for v in (values, low, high)]
                if method == "shape" and all(None not in v for v in vectors):
                    vectors = [center(v) for v in vectors]
                choice = estimate(*vectors)
                rep, edit = grade(choice)
                k = (space, step, method)
                if k in controls:
                    check_control(choice, rep, edit, controls[k], not holdout)
                yield dict(
                    source=space,
                    step=step,
                    method=method,
                    tapes=len(indices),
                    widths_mm=series(raw) if step == 0 and method == "absolute" else "",
                    low_mm=series(low)
                    if space == "geo_flat" and step == 0 and method == "absolute"
                    else "",
                    high_mm=series(high)
                    if space == "geo_flat" and step == 0 and method == "absolute"
                    else "",
                    choice=choice,
                    repair=rep,
                    edit=edit,
                    joint=rep * edit,
                )


def run(a):
    holdout = a.block in HOLDOUT
    lo, hi, n = (HOLDOUT if holdout else BLOCKS)[a.block][:3]
    roster = read(a.root / (a.block + "_prior128") / "registration.json")
    if roster["rank_range"] != [lo, hi]:
        raise ValueError("Unexpected source registration")
    if holdout:
        source = [
            r
            for r in table(a.reports / HOLDOUT[a.block][3])
            if r["source"] == "geo_surface"
            and float(r["fraction"]) == 0.25
            and float(r["ruler_mm"]) == 5
        ]
    else:
        source = [
            r
            for r in table(a.reports / "cap_two_sleeve_widths.csv")
            if r["block"] == a.block and r["stations"] in ("quarter", "both")
        ]
    ranks = {int(r["rank"]) for r in source}
    if len(ranks) != n or len(source) != (1 if holdout else 8) * n:
        raise ValueError("Incomplete archived controls")
    seen = set()
    for rank, gid, folder, truth, _ in releases(roster, a.dataset):
        ref = [r for r in source if int(r["rank"]) == rank]
        if rank in seen or not ref or any(float(r["ratio"]) != truth for r in ref):
            raise ValueError("Unexpected garment")
        seen.add(rank)
        control = {
            ("geo_surface", 5, "quarter")
            if holdout
            else (r["source"], int(r["step"]), r["stations"]): r
            for r in ref
        }
        with TemporaryDirectory(dir=a.output.parent) as tmp:
            for result in garment(gid, folder, truth, Path(tmp), control, holdout):
                yield dict(block=a.block, rank=rank, truth=truth, **result)
    if seen != ranks:
        raise ValueError("Missing registered garment")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "dataset", "reports", "output"):
        p.add_argument(field, type=Path)
    p.add_argument("--block", required=True, choices=tuple(BLOCKS) + tuple(HOLDOUT))
    a = p.parse_args()
    result = list(run(a))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)
