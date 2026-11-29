"""Compare gather recovery with paired confidence intervals that resample garments."""

import argparse
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def summarize(report):
    records = report["damage_strata"]
    if len(records) != report["n"] or len({r["id"] for r in records}) != len(records):
        raise ValueError("Incomplete or duplicated garment strata")
    draws = np.random.default_rng(0).integers(len(records), size=(5000, len(records)))
    reference = report["reference_arm"]
    result = {}
    groups = ("still_valid", "newly_failed")
    for label, selection in [(g, (g,)) for g in groups] + [("all", groups)]:
        sizes = np.array(
            [sum(r["groups"][g]["seams"] for g in selection) for r in records]
        )
        n = int(sizes.sum())
        if not n:
            result[label] = {"seams": 0}
            continue
        totals = sizes[draws].sum(1)
        included = totals > 0
        methods = records[0]["groups"][selection[0]]["numeric_correct"]
        counts = {
            m: np.array(
                [
                    sum(r["groups"][g]["numeric_correct"][m] for g in selection)
                    for r in records
                ]
            )
            for m in methods
        }
        table = {}
        for m, v in counts.items():
            if np.any(v > sizes) or np.any(v < 0):
                raise ValueError("Numerator outside stratum")
            delta = v - counts[reference]
            distribution = 100 * delta[draws].sum(1)[included] / totals[included]
            table[m] = {
                "correct": int(v.sum()),
                "minus_reference_pp": 100 * int(delta.sum()) / n,
                "ci95_pp": np.quantile(distribution, [0.025, 0.975]).tolist(),
            }
        result[label] = {
            "seams": n,
            "garments": int((sizes > 0).sum()),
            "valid_draws": int(included.sum()),
            "methods": table,
        }
    return {"reference_arm": reference, "garments": len(records), "strata": result}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("score", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    record_json(a.out, summarize(json.loads(a.score.read_text())))
