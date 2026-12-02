"""Measure the separate contributions of sleeve station, drape and rounding to continuous repair."""

import argparse
import csv
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from edit_matched_cap_intents import read
from resolve_plain_sleeve_reach import table
from test_open_sleeve_intents import BLOCKS, observation_candidates
from test_transverse_sleeve_tape import observed_lines, released_task, releases


def estimate(values, low, high):
    if any(v is None for triple in zip(values, low, high, strict=True) for v in triple):
        return None
    span = [h - l for l, h in zip(low, high, strict=True)]
    norm = sum(d * d for d in span)
    if norm < 1e-12:
        return None
    fraction = (
        sum(d * (v - l) for d, v, l in zip(span, values, low, strict=True)) / norm
    )
    return 1 + 0.2 * min(1, max(0, fraction))


def garment(gid, folder, rank, truth, tmp, ref):
    actual, repair, grade = released_task(gid, folder, truth, tmp, program_bounds=True)
    stations = (0.25, 0.5)
    ends = observation_candidates(folder, repair(1.2), tmp, stations)
    marks = observed_lines(tmp, folder, folder.name, actual, stations, True)
    for space in ("geo_flat", "geo_surface"):
        for step in (0, 5):
            for label, positions in (
                ("quarter", stations[:1]),
                ("half", stations[1:]),
                ("both", stations),
            ):
                values = [marks[s][space] for s in positions]
                if step:
                    values = [
                        None if v is None else step * math.floor(v / step + 0.5)
                        for v in values
                    ]
                low, high = ([end[s] for s in positions] for end in ends)
                choice = estimate(values, low, high)
                first, second = grade(choice)
                if space == "geo_surface" and step == 5 and label == "quarter":
                    if (
                        choice is None
                        or abs(choice - float(ref["choice"])) > 1e-8
                        or (first, second) != (int(ref["repair"]), int(ref["edit"]))
                    ):
                        raise ValueError(
                            "Archived single-station control did not reproduce"
                        )
                yield dict(
                    rank=rank,
                    ratio=truth,
                    source=space,
                    step=step,
                    stations=label,
                    quarter_mm=marks[0.25][space],
                    half_mm=marks[0.5][space],
                    quarter_low_mm=ends[0][0.25],
                    quarter_high_mm=ends[1][0.25],
                    half_low_mm=ends[0][0.5],
                    half_high_mm=ends[1][0.5],
                    choice=choice,
                    repair=first,
                    edit=second,
                    joint=first * second,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "dataset", "reports", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = []
    for block, (lo, hi, n) in BLOCKS.items():
        cfg = read(args.root / (block + "_prior128") / "registration.json")
        ref = {
            int(r["rank"]): r
            for r in table(args.reports / ("cap_open_width_" + block + ".csv"))
            if r["method"] == "continuous"
        }
        if cfg["rank_range"] != [lo, hi] or len(ref) != n:
            raise ValueError("Changed roster")
        seen = set()
        for rank, gid, folder, truth, _ in releases(cfg, args.dataset):
            if rank in seen or truth != float(ref[rank]["ratio"]):
                raise ValueError("Design mismatch")
            seen.add(rank)
            with TemporaryDirectory(dir=args.output.parent) as tmp:
                rows.extend(
                    dict(block=block, **r)
                    for r in garment(gid, folder, rank, truth, Path(tmp), ref[rank])
                )
        if seen != set(ref):
            raise ValueError("Missing eligible release")
    if len(rows) != 360:
        raise ValueError("Incomplete station comparisons")
    with args.output.open("x", newline="") as dest:
        writer = csv.DictWriter(dest, rows[0])
        writer.writeheader()
        writer.writerows(rows)
