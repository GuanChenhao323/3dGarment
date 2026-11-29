"""Compare blind cap detectors at view-specific calibration budgets and by paired design."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from localize_sleeve_damage import METHODS, digest, evaluate
from prepare_recovered_drapes import record_json


def ranks_and_counts(rows, method, cut):
    outcomes = []
    for r in rows:
        truth = np.asarray(r["broken"], bool)[r["eligible"]]
        score = np.asarray(r["scores"].get(method, [-np.inf] * 4))[r["eligible"]]
        flag = score > cut
        outcomes.append((score, truth, np.array_equal(truth, flag)))
    return outcomes


def compare(rows):
    out = {}
    for view in ("clean", "sparse", "broad"):
        cal = [r for r in rows if r["cohort"] == "calibration" and r["view"] == view]
        test = [r for r in rows if r["cohort"] == "test" and r["view"] == view]
        table = {}
        for budget in (0.01, 0.05, 0.10):
            cuts = {}
            points = {}
            for name in METHODS:
                valid = sorted(
                    s
                    for r in cal
                    if r["scores"]
                    for s, b, e in zip(r["scores"][name], r["broken"], r["eligible"])
                    if e and not b
                )
                cuts[name] = valid[-1 - int(budget * len(valid))]
                points[name] = ranks_and_counts(test, name, cuts[name])
            metrics = evaluate(test, cuts)
            damage = np.array([t.any() for _, t, _ in points["mixture"]])
            for name, v in points.items():
                scores = np.concatenate([s for s, _, _ in v])
                truth = np.concatenate([t for _, t, _ in v])
                ranks = rankdata(scores)
                npos = truth.sum()
                nneg = len(truth) - npos
                metrics[name]["auc"] = (
                    float((ranks[truth].sum() - npos * (npos + 1) / 2) / (npos * nneg))
                    if npos and nneg
                    else None
                )
                if damage.any():
                    diff = (
                        np.array([x[2] for x in points["mixture"]], int)
                        - np.array([x[2] for x in v], int)
                    )[damage]
                    rng = np.random.default_rng(323)
                    draws = rng.integers(len(diff), size=(3000, len(diff)))
                    metrics[name]["mixture_minus_control_exact_damaged_pp"] = [
                        float(diff.mean() * 100),
                        *(
                            100 * np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
                        ).tolist(),
                    ]
            table[str(budget)] = {"cuts": cuts, "metrics": metrics}
        out[view] = table
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    j = json.loads(a.results.read_text())
    record_json(
        a.out,
        {
            "source": digest(Path(__file__)),
            "detection": digest(a.results),
            "summary": compare(j["rows"]),
        },
    )
