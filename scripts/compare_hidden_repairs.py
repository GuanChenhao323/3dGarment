"""Compare restoration on identical hidden-damage seams, resampling whole garments."""

import argparse
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def trace(record):
    rows = {}
    for r in record["hidden_trace"]:
        key = r["id"], frozenset(map(tuple, r["edges"]))
        if key in rows:
            raise ValueError("Repeated hidden-damage pair")
        rows[key] = r
    return rows


def compare(baseline, challenger):
    reference, proposed = map(trace, (baseline, challenger))
    if (
        reference.keys() != proposed.keys()
        or baseline["by_garment"] != challenger["by_garment"]
    ):
        raise ValueError("Different evaluation cohort")
    ids = {gid: i for i, gid in enumerate(sorted(baseline["by_garment"]))}
    tally = np.zeros((len(ids), 3), dtype=int)
    for key, old in reference.items():
        new = proposed[key]
        if (
            new["type"] != old["type"]
            or new["length_errors_mm"]["input"] != old["length_errors_mm"]["input"]
        ):
            raise ValueError("Different input error or seam type")
        good = [entry["length_errors_mm"]["prior"] <= 3 for entry in (old, new)]
        tally[ids[key[0]]] += [
            1,
            int(good[1] and not good[0]),
            int(good[0] and not good[1]),
        ]
    rng = np.random.default_rng(0)
    totals = tally[rng.integers(len(tally), size=(5000, len(tally)))].sum(axis=1)
    nonempty = totals[totals[:, 0] > 0]
    if not len(nonempty):
        raise ValueError("No hidden damage")
    rates = (nonempty[:, 1] - nonempty[:, 2]) / nonempty[:, 0]
    n, gains, losses = map(int, tally.sum(axis=0))
    return {
        "roster": len(ids),
        "eligible_garments": int(np.count_nonzero(tally[:, 0])),
        "seams": n,
        "gains": gains,
        "losses": losses,
        "difference_percentage_points": 100 * (gains - losses) / n,
        "garment_bootstrap_95_percentage_points": (
            100 * np.quantile(rates, [0.025, 0.975])
        ).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "challenger", "out"):
        p.add_argument("--" + key, required=True, type=Path)
    a = p.parse_args()
    result = compare(
        json.loads(a.baseline.read_text()), json.loads(a.challenger.read_text())
    )
    record_json(a.out, result)
    print(json.dumps(result))
