"""Bound two-body edits when the archive writer reads a rounded cuff circumference."""

import argparse
import csv
import math
from bisect import bisect_right
from pathlib import Path

import yaml
from assets.bodies.body_params import BodyParameters
from cuff_profile_code import (
    MIN_CHANGE,
    advance,
    encode_response,
    probe_codebook,
    width,
)
from edit_repaired_cuff_fullness import redraft_spec
from test_cuff_wrist_memory import dimensions, roster


def observation_bins(lo, hi, p, step):
    low, high = (width(z, p) for z in (lo, hi))
    first, last = (math.floor(y / step + 0.5) for y in (low, high))
    return [
        (
            i,
            lo if i == first else max(lo, MIN_CHANGE * (i - 0.5) * step / p[0]),
            hi if i == last else min(hi, MIN_CHANGE * (i + 0.5) * step / p[0]),
        )
        for i in range(first, last + 1)
    ]


def loss(left, right, center, profiles):
    return max(
        abs(width(z, p) - width(center, p)) for z in (left, right) for p in profiles
    )


def baseline_error(bins, p, profiles, cells, lo, hi, step):
    errors = []
    for q, left, right in bins:
        y = min(width(hi, p), max(width(lo, p), q * step))
        representative = cells[encode_response(y, cells, p)][1]
        errors.append(loss(left, right, representative, profiles))
    return max(errors)


def rounded_code(bins, profiles, symbols):
    ends = [b for _, _, b in bins]

    def cover(error):
        index = 0
        groups = []
        while index < len(bins) and len(groups) < symbols:
            center = min(ends[-1], advance(bins[index][1], profiles, error))
            stop = bisect_right(ends, advance(center, profiles, error))
            if stop <= index:
                break
            groups.append((index, stop, center))
            index = stop
        return groups, index == len(bins)

    low, high = (
        0.0,
        max(width(ends[-1], p) - width(bins[0][1], p) for p in profiles) + 1e-7,
    )
    for _ in range(55):
        mid = (low + high) / 2
        if cover(mid)[1]:
            high = mid
        else:
            low = mid
    groups, complete = cover(high)
    if not complete:
        raise ValueError("Rounded ruler not covered")
    centers = [center for i, j, center in groups for _ in range(i, j)]
    return max(
        loss(a, b, m, profiles) for (_, a, b), m in zip(bins, centers, strict=True)
    ), centers


def run(a):
    for cohort in ("broad", "replication", "fresh"):
        for pos, (batch, shape, sid) in roster(a.root, cohort, a.assembly, a.fresh):
            dirs = [a.data / batch / s / sid for s in (shape, "random_body")]
            cfg = [
                yaml.safe_load((d / (sid + "_design_params.yaml")).read_text())[
                    "design"
                ]
                for d in dirs
            ]
            if shape != "default_body" or cfg[0] != cfg[1]:
                raise ValueError("Different source program")
            prof = []
            for d in dirs:
                body = BodyParameters(str(d / (sid + "_body_measurements.yaml")))
                prof.append(
                    (
                        dimensions(redraft_spec(sid, body, cfg[0], 1))[0],
                        10 * body["wrist"],
                    )
                )
            lower, upper = cfg[0]["sleeve"]["cuff"]["top_ruffle"]["range"]
            lo, hi = (
                1 / upper,
                min(MIN_CHANGE / lower, *(w / l for l, w in prof)) * (1 - 1e-8),
            )
            if hi <= lo:
                yield {
                    "cohort": cohort,
                    "position": pos,
                    "status": "no_common_interval",
                }
                continue
            first, cells = probe_codebook(lo, hi, prof, 2, "first-release")
            for step in (0.5, 1.0, 2.0, 5.0, 10.0):
                results = []
                for i, p in enumerate(prof):
                    bins = observation_bins(lo, hi, p, step)
                    optimum, centers = rounded_code(bins, prof, 4)
                    results.append(optimum)
                    for (q, left, right), m in zip(bins, centers, strict=True):
                        if left > right + 1e-10 or not lo <= m <= hi:
                            raise ValueError("Invalid response interval")
                        z = (left + right) / 2
                        if (
                            right - left > 1e-10
                            and math.floor(width(z, p) / step + 0.5) != q
                        ):
                            raise ValueError(
                                "Response interval crosses a rounding boundary"
                            )
                    if first == i:
                        raw = baseline_error(bins, p, prof, cells, lo, hi, step)
                if min(results) > raw + 1e-6:
                    raise ValueError("Optimized partition loses to feasible baseline")
                yield {
                    "cohort": cohort,
                    "position": pos,
                    "status": "scored",
                    "step_mm": step,
                    "exact_probe": first,
                    "rounded_probe": results.index(min(results)),
                    "round_then_apply_mm": raw,
                    "same_probe_repartition_mm": results[first],
                    "best_rounded_mm": min(results),
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "assembly", "fresh", "data", "out"):
        parser.add_argument(k, type=Path)
    a = parser.parse_args()
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(
            f,
            [
                "cohort",
                "position",
                "status",
                "step_mm",
                "exact_probe",
                "rounded_probe",
                "round_then_apply_mm",
                "same_probe_repartition_mm",
                "best_rounded_mm",
            ],
        )
        w.writeheader()
        for row in run(a):
            w.writerow(row)
            f.flush()
