"""Calibrate comparable false-positive budgets and compare bilateral intent scores by paired AUC."""

import argparse
import json
from pathlib import Path

import numpy as np
from prepare_recovered_drapes import record_json


def compare(cal, test):
    if (
        cal["source"] != test["source"]
        or cal["fit"] != test["fit"]
        or {r["design"] for r in cal["rows"]} & {r["design"] for r in test["rows"]}
    ):
        raise ValueError(
            "Different methods or overlapping calibration and test designs"
        )
    summary = {}
    for scope in ("all", "predicted"):
        calibration = [
            r
            for r in cal["rows"]
            if not r["asymmetry"] and (scope == "all" or r["available"])
        ]
        keys = ("model", "side_means", "both_halves")
        thresholds = {
            k: float(
                np.sort([r["scores"][k] for r in calibration])[
                    -1 - len(calibration) // 100
                ]
            )
            for k in keys
        }
        for view in ("clean", "sparse", "broad"):
            rs = [
                r
                for r in test["rows"]
                if r["view"] == view and (scope == "all" or r["available"])
            ]
            pos = [r for r in rs if r["asymmetry"]]
            neg = [r for r in rs if not r["asymmetry"]]
            if len(pos) < 2 or len(neg) < 2:
                raise ValueError("Insufficient cases for paired uncertainty")
            stats = {}
            matrices = {}
            for k in keys:
                a = np.array([r["scores"][k] for r in pos])
                b = np.array([r["scores"][k] for r in neg])
                z = (a[:, None] > b) + 0.5 * (a[:, None] == b)
                matrices[k] = z
                stats[k] = {
                    "auc": float(z.mean()),
                    "tp": int((a > thresholds[k]).sum()),
                    "fp": int((b > thresholds[k]).sum()),
                    "threshold": thresholds[k],
                }
            for k in keys[1:]:
                d = matrices["model"] - matrices[k]
                se = np.sqrt(
                    d.mean(axis=1).var(ddof=1) / len(pos)
                    + d.mean(axis=0).var(ddof=1) / len(neg)
                )
                stats[k]["model_minus_rule_auc_ci95"] = [
                    float(d.mean() - 1.96 * se),
                    float(d.mean() + 1.96 * se),
                ]
            outcomes = {
                a: [r["factor_accuracy"][a] for r in rs]
                for a in rs[0]["factor_accuracy"]
            }
            for k in keys:
                take_side = [r["scores"][k] > thresholds[k] for r in rs]
                for estimates in [
                    ("shared_model", "separate_model"),
                    ("median_all_four", "median_target_side"),
                ]:
                    outcomes[k + "_" + estimates[0]] = [
                        r["factor_accuracy"][estimates[int(side)]]
                        for r, side in zip(rs, take_side)
                    ]
            ref = np.array(outcomes["mixture_model"], int)
            draws = np.random.default_rng(0).integers(len(rs), size=(5000, len(rs)))
            numeric = {}
            for a, values in outcomes.items():
                diff = ref - np.array(values, int)
                numeric[a] = {
                    "pass": sum(values),
                    "broken_pass": sum(ok and r["broken"] for ok, r in zip(values, rs)),
                    "asymmetric_pass": sum(
                        ok and r["asymmetry"] for ok, r in zip(values, rs)
                    ),
                    "mixture_gains": int((diff > 0).sum()),
                    "mixture_losses": int((diff < 0).sum()),
                    "mixture_difference_ci95_pp": (
                        100 * np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
                    ).tolist(),
                }
            summary[scope + "_" + view] = {
                "calibration_neg_views": len(calibration),
                "positive_designs": len(pos),
                "negative_designs": len(neg),
                "rules": stats,
                "broken": sum(r["broken"] for r in rs),
                "numeric": numeric,
            }
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("calibration", "test", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    record_json(
        a.out,
        compare(json.loads(a.calibration.read_text()), json.loads(a.test.read_text())),
    )
