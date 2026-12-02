"""Certify when finite-precision width measurements merge incompatible sleeve repairs."""

import argparse
import csv
import math
from itertools import combinations
from pathlib import Path

from edit_matched_cap_intents import read
from localize_sleeve_damage import digest
from probe_program_cap_ambiguity import canonical
from resolve_plain_sleeve_reach import table
from sewable.core.pattern import load_garmentcode
from transfer_sleeve_witnesses import cap_edges


def rounded(value, step):
    return step * math.floor(value / step + 0.5)


def noise_infimum(first, second, step):
    low, high = sorted((first, second))
    center = rounded((low + high) / 2, step)
    return max(0.0, high - (center + step / 2), (center - step / 2) - low)


def design(fields, gid, observations):
    sid = gid.split("__")[-1]
    expected = {(r, j) for r in (1.05, 1.1, 1.15) for j in (0, 1)}
    if {
        (float(row["ratio"]), int(row["repeat"])) for row in observations
    } != expected or len(observations) != 6:
        raise ValueError("Changed target roster")
    cap_lengths = {}
    for row in observations:
        r, j = float(row["ratio"]), int(row["repeat"])
        folder = fields / "targets" / sid / f"{r:.2f}"
        cut = folder / (sid + "_specification.json")
        meta = read(folder / str(j) / "result.json")
        if (
            meta["protocol"]["spec"] != digest(cut)
            or meta["protocol"]["id"] != gid
            or meta["protocol"]["ratio"] != r
            or meta["protocol"]["repeat"] != j
        ):
            raise ValueError("Different target simulation")
        if rounded(float(row["width_raw_mm"]), 5) != int(row["measurement_mm"]):
            raise ValueError("Recorded rounding changed")
        if r not in cap_lengths:
            target = load_garmentcode(read(cut))
            caps = cap_edges(canonical(target))
            if len(caps) != 4:
                raise ValueError("Expected four registered sleeve seams")
            cap_lengths[r] = {
                edge: target.edge(edge).length() for edge, _ in caps.values()
            }
    for a, b in combinations(observations, 2):
        first, second = float(a["ratio"]), float(b["ratio"])
        if first == second:
            continue
        u, v = float(a["width_raw_mm"]), float(b["width_raw_mm"])
        l, m = cap_lengths[first], cap_lengths[second]
        if l.keys() != m.keys():
            raise ValueError("Different sleeve-cap addresses")
        gap = max(abs(l[k] - m[k]) for k in l)
        yield dict(
            rank=a["rank"],
            ratio_a=first,
            repeat_a=a["repeat"],
            ratio_b=second,
            repeat_b=b["repeat"],
            width_a_mm=u,
            width_b_mm=v,
            max_cap_gap_mm=gap,
            minimax_lower_mm=gap / 2,
            share_5=int(rounded(u, 5) == rounded(v, 5)),
            share_10=int(rounded(u, 10) == rounded(v, 10)),
            noise_to_shared_5_mm=noise_infimum(u, v, 5),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "reports", "output"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    rows = []
    used = set()
    for group, field in (
        ("original", "field_interior_replay"),
        ("replication", "midpoint_replication/fields"),
    ):
        f = a.root / field
        cfg = read(f / "protocol.json")
        if len(set(cfg["cases"])) != 4 or used.intersection(cfg["cases"]):
            raise ValueError("Overlapping or incomplete source roster")
        used.update(cfg["cases"])
        obs = table(a.reports / ("cap_interior_width_" + group + ".csv"))
        for i, gid in enumerate(cfg["cases"], 1):
            subset = [
                r for r in obs if r["method"] == "flat_width" and int(r["rank"]) == i
            ]
            rows.extend(dict(cohort=group, **row) for row in design(f, gid, subset))
    if len(rows) != 96:
        raise ValueError("Missing cross-history comparisons")
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
