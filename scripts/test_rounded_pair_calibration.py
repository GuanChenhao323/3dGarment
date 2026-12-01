"""Bound two-body edits when the archive writer reads a rounded cuff circumference."""

import argparse
import csv
import itertools
import math
from bisect import bisect_right
from copy import deepcopy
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


def native_worst(sid, cfg, bodies, prof, probe, step, bins, centers):
    def draft(z, body, c):
        design = deepcopy(cfg)
        design["sleeve"]["cuff"]["top_ruffle"]["v"] = 1 / z
        return dimensions(redraft_spec(sid, bodies[body], design, c))[1]

    i = max(
        range(len(bins)), key=lambda i: loss(bins[i][1], bins[i][2], centers[i], prof)
    )
    q, l, r = bins[i]
    error = 0.0
    # Approach both bin boundaries from the interior and check the observed native reading.
    for z in (l + (r - l) * 1e-5, r - (r - l) * 1e-5):
        observed = draft(z, probe, MIN_CHANGE)
        if math.floor(observed / step + 0.5) != q:
            raise ValueError("Native calibration selected a different rounded reading")
        for body in range(2):
            actual = draft(z, body, MIN_CHANGE)
            predicted = draft(centers[i], body, MIN_CHANGE)
            error = max(error, abs(actual - predicted))
    bound = loss(l, r, centers[i], prof)
    if abs(error - bound) > 0.002:
        raise ValueError("Native witness disagrees with the width-domain bound")
    return error


def combined_bins(lo, hi, profiles, step):
    boundaries = {lo, hi}
    for p in profiles:
        boundaries.update(right for _, _, right in observation_bins(lo, hi, p, step))
    ordered = sorted(boundaries)
    result = []
    for l, r in itertools.pairwise(ordered):
        key = tuple(math.floor(width((l + r) / 2, p) / step + 0.5) for p in profiles)
        if result and result[-1][0] == key:
            result[-1] = (key, result[-1][1], r)
        else:
            result.append((key, l, r))
    if len({key for key, _, _ in result}) != len(result):
        raise ValueError("Non-monotone paired readings")
    # The endpoint may round to a new observation. Its limiting value is also
    # covered by the preceding cell when evaluating supremum width error.
    return result


def compare_information(lo, hi, profiles, step):
    tables = [observation_bins(lo, hi, p, step) for p in profiles]
    joint = combined_bins(lo, hi, profiles, step)

    # A single rounded reading cannot distinguish the ends of its preimage.
    # Half their largest separation bounds any output, even a non-native one.
    def lower_bound(t):
        return max((width(r, p) - width(l, p)) / 2 for _, l, r in t for p in profiles)

    out = {
        "one_lower_bound": min(lower_bound(t) for t in tables),
        "both_lower_bound": lower_bound(joint),
    }
    for name, symbols in (("two_bits", 4), ("three_bits", 8), ("all_readings", None)):
        out["one_" + name] = min(
            rounded_code(t, profiles, symbols or len(t))[0] for t in tables
        )
        out["both_" + name] = rounded_code(joint, profiles, symbols or len(joint))[0]
    return out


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
            bodies = []
            for d in dirs:
                body = BodyParameters(str(d / (sid + "_body_measurements.yaml")))
                bodies.append(body)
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
                if a.information_limit:
                    if step in (5.0, 10.0):
                        yield {
                            "cohort": cohort,
                            "position": pos,
                            "status": "scored",
                            "step_mm": step,
                            **compare_information(lo, hi, prof, step),
                        }
                    continue
                if a.native_replay and step != 5.0:
                    continue
                results = []
                plans = []
                for i, p in enumerate(prof):
                    bins = observation_bins(lo, hi, p, step)
                    optimum, centers = rounded_code(bins, prof, 4)
                    results.append(optimum)
                    plans.append((bins, centers))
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
                best = results.index(min(results))
                extra = {}
                if a.native_replay:
                    extra["native_worst_mm"] = native_worst(
                        sid, cfg[0], bodies, prof, best, step, *plans[best]
                    )
                yield {
                    **extra,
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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--native-replay", action="store_true")
    mode.add_argument("--information-limit", action="store_true")
    a = parser.parse_args()
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(
            f,
            [
                "cohort",
                "position",
                "status",
                "step_mm",
                *(
                    [
                        prefix + "_" + suffix
                        for suffix in (
                            "two_bits",
                            "three_bits",
                            "all_readings",
                            "lower_bound",
                        )
                        for prefix in ("one", "both")
                    ]
                    if a.information_limit
                    else [
                        "exact_probe",
                        "rounded_probe",
                        "round_then_apply_mm",
                        "same_probe_repartition_mm",
                        "best_rounded_mm",
                    ]
                ),
                *(["native_worst_mm"] if a.native_replay else []),
            ],
        )
        w.writeheader()
        for row in run(a):
            w.writerow(row)
            f.flush()
