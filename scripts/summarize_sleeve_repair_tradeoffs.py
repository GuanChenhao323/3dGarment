"""Compute paired uncertainty for garment harm and complete preserved repair on the independent test set."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta
from calibrate_sleeve_repair_harm import statistics
from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json


def interval(k, n):
    return [
        0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1)),
        1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k)),
    ]


def summarize(a):
    ref = json.loads((a.run / "test_summary.json").read_text())
    if ref["calibration"] != digest(a.run / "calibration.json"):
        raise ValueError("Calibration changed")
    cases = {}
    for path in a.run.glob("test_rand*.json"):
        rec = json.loads(path.read_text())
        group = cases.setdefault(rec["id"], {})
        if rec["view"] in group:
            raise ValueError("Duplicated design and view")
        group[rec["view"]] = rec
    if len(cases) != 442:
        raise ValueError("Expected 442 complete test designs")
    methods = sorted(
        {
            "all_four",
            "known_damage",
            "mixture",
            *(a for ms in ref["selected"].values() for a in ms.values()),
        }
    )
    outcomes = {}
    for method in methods:
        aggregate = statistics(cases, method)
        if aggregate != ref["outcomes"][method]:
            raise ValueError("Unmatched independent summary")
        rows = [statistics({rid: cases[rid]}, method) for rid in sorted(cases)]
        outcomes[method] = {"harm": np.array([r["harm"] for r in rows], int)}
        for v in ("sparse", "broad"):
            outcomes[method][v] = np.array(
                [r["views"][v]["strict_all"] for r in rows if r["views"][v]["damaged"]],
                int,
            )
    contrasts = {}
    for budget, chosen in ref["selected"].items():
        primary = chosen["mixture"]
        comparisons = {}
        for control in sorted({"mixture", "known_damage", *chosen.values()}):
            stats = {}
            for key, obs in outcomes[primary].items():
                diff = obs - outcomes[control][key]
                draws = np.random.default_rng(323).integers(
                    len(diff), size=(4000, len(diff))
                )
                stats[key] = {
                    "n": len(diff),
                    "plus": int((diff > 0).sum()),
                    "minus": int((diff < 0).sum()),
                    "difference_pp": float(100 * diff.mean()),
                    "ci95_pp": (
                        100 * np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
                    ).tolist(),
                }
            comparisons[control] = stats
        contrasts[budget] = {"primary": primary, "comparisons": comparisons}
    record_json(
        a.out,
        {
            "source_summary": digest(a.run / "test_summary.json"),
            "matched": contrasts,
            "harm_ci95": {
                m: interval(int(r["harm"].sum()), len(r["harm"]))
                for m, r in outcomes.items()
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    summarize(p.parse_args())
