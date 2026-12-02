"""Transfer site-specific residual envelopes between two registered draping cohorts."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from score_sequential_sleeve_sites import RATIOS, SITES, rows
from sleeve_query_geometry import rounded


def calibration(bank):
    residuals = defaultdict(list)
    for r in bank:
        index = RATIOS.index(float(r["truth"]))
        estimate = r[f"draped_{index}"]
        if r["measured_mm"] and estimate:
            residuals[float(r["site"])].append(
                abs(float(r["measured_mm"]) - float(estimate))
            )
    if set(residuals) != set(SITES):
        raise ValueError("Missing calibration at one or more sites")
    return {s: (max(v), len(v)) for s, v in residuals.items()}


def transfer(origin, target, controls):
    if {r["cohort"] for r in origin} & {r["cohort"] for r in target}:
        raise ValueError("The two cohorts must be distinct")
    caps = calibration(origin)
    observations = {(r["rank"], r["truth"], r["repeat"], r["site"]): r for r in target}
    decisions = [
        r
        for r in controls
        if r["model"] == "draped" and r["policy"] in ("chosen1", "proximal")
    ]
    if len(decisions) != 48:
        raise ValueError("Changed target roster")
    for c in decisions:
        r = observations[c["rank"], c["truth"], c["repeat"], c["sites"]]
        radius, n = caps[float(r["site"])]
        bin_mm = rounded(float(r["measured_mm"]), 5) if r["measured_mm"] else None
        allowed = []
        for i in range(len(RATIOS)):
            ref = r[f"draped_{i}"]
            if (
                ref
                and bin_mm is not None
                and float(ref) + radius >= bin_mm - 2.5
                and float(ref) - radius < bin_mm + 2.5
            ):
                allowed.append(i)
        choice = allowed[0] if len(allowed) == 1 else None
        yield dict(
            cohort=r["cohort"],
            rank=r["rank"],
            truth=r["truth"],
            repeat=r["repeat"],
            policy=c["policy"],
            site=r["site"],
            calibration_observations=n,
            radius_mm=radius,
            compatible_count=len(allowed),
            choice=RATIOS[choice] if choice is not None else None,
            joint=int(
                choice is not None
                and int(r[f"repair_{choice}"])
                and int(r[f"edit_{choice}"])
            ),
            original_choice=c["choice"],
            original_joint=c["joint"],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    cohorts = ("original", "replication")
    banks = {c: rows(a.reports / f"cap_site_bank_{c}.csv") for c in cohorts}
    result = []
    for src, dest in (cohorts, cohorts[::-1]):
        controls = rows(a.reports / f"cap_site_sequential_{dest}.csv")
        result.extend(transfer(banks[src], banks[dest], controls))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)
