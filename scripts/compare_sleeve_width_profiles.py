"""Compare the absolute width and shape of a measured transverse sleeve profile."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from score_sequential_sleeve_sites import RATIOS, SITES, rows
from sleeve_query_geometry import rounded


def center(values):
    offset = fmean(values)
    return [v - offset for v in values]


def closest(readings, candidates, shape):
    if any(x is None for x in readings) or any(
        v is None for c in candidates for v in c
    ):
        return None, None
    errors = []
    for profile in candidates:
        delta = [v - c for v, c in zip(readings, profile, strict=True)]
        residuals = center(delta) if shape else delta
        errors.append(sum(e * e for e in residuals))
    order = sorted(range(len(errors)), key=errors.__getitem__)
    gap = errors[order[1]] - errors[order[0]]
    return (None if math.isclose(gap, 0, abs_tol=1e-8) else order[0]), gap


def compare(source, controls):
    groups = defaultdict(dict)
    for r in rows(source):
        key = (r["rank"], r["truth"], r["repeat"])
        site = float(r["site"])
        if site in groups[key]:
            raise ValueError("Duplicate station")
        groups[key][site] = r
    primary = {
        (r["rank"], r["truth"], r["repeat"]): r
        for r in rows(controls)
        if r["policy"] == "chosen1" and r["model"] == "draped"
    }
    if set(groups) != set(primary) or len(groups) != 24:
        raise ValueError("Target roster changed")
    for key, record in groups.items():
        if set(record) != set(SITES):
            raise ValueError("Missing stations")
        old = primary[key]
        sample = record[0.125]
        for model in ("flat", "draped"):
            for step in (0, 5):
                for name, sites in (
                    ("proximal", SITES[:1]),
                    ("absolute", SITES),
                    ("shape", SITES),
                ):
                    obs = [record[s]["measured_mm"] for s in sites]
                    obs = [
                        None if not v else rounded(float(v), step) if step else float(v)
                        for v in obs
                    ]
                    refs = [
                        [
                            float(record[s][f"{model}_{i}"])
                            if record[s][f"{model}_{i}"]
                            else None
                            for s in sites
                        ]
                        for i in range(len(RATIOS))
                    ]
                    i, gap = closest(obs, refs, name == "shape")
                    yield dict(
                        cohort=sample["cohort"],
                        rank=key[0],
                        truth=key[1],
                        repeat=key[2],
                        model=model,
                        step=step,
                        method=name,
                        tapes=len(sites),
                        choice=RATIOS[i] if i is not None else None,
                        joint=int(
                            i is not None
                            and int(sample[f"repair_{i}"])
                            and int(sample[f"edit_{i}"])
                        ),
                        residual_gap_mm2=gap,
                        original_choice=old["choice"],
                        original_joint=old["joint"],
                    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    result = []
    for group in ("original", "replication"):
        result.extend(
            compare(
                a.reports / f"cap_site_bank_{group}.csv",
                a.reports / f"cap_site_sequential_{group}.csv",
            )
        )
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)
