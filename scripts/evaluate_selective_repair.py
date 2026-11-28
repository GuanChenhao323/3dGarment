"""Evaluate a no-edit decision against paired clean and sparsely damaged garments."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import lengths, relations, residual, training_bands
from trace_sparse_repairs import by_id


def anomaly(record, prediction, bands):
    labels = relations(prediction)
    score = 0.0
    for key, obs in lengths(record).items():
        if len(labels[key]) != 1:
            return None
        bucket, val = residual(key, obs, labels[key][0])
        lo, hi = bands.get(bucket, (0.0, 0.0))
        score = max(score, -val - lo, val - hi)
    return score


def view(records, predictions, repairs, bands):
    preds, cached = by_id(predictions), by_id(repairs)
    with records.open() as f:
        inputs = list(map(json.loads, islice(f, 12, 500)))
    if len(inputs) != 488 or [r["id"] for r in inputs] != list(cached):
        raise ValueError("Mismatched applied repairs")
    cases = []
    for r in inputs:
        gid = r["id"]
        ref = cached[gid]
        try:
            risk = anomaly(r, preds[gid]["text"], bands)
            nominal = anomaly(r, preds[gid]["text"], {})
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError):
            risk = nominal = None
        g = ref["arms"]["group_l1_0.98"]
        # A malformed graph leaves the input untouched in the selective policy.
        cases.append(
            {
                "id": gid,
                "risk": risk,
                "nominal": nominal,
                "input": ref["raw"],
                "solver": g,
            }
        )
    return cases


def endpoints(cases, mode, threshold=1.0):
    counts = {
        "n": len(cases),
        "invoked": 0,
        "feasible_invocations": 0,
        "unresolved_signal": 0,
        "input_failed": 0,
        "input_fails_output_passes": 0,
        "input_passes_output_fails": 0,
        "output_checks_pass": 0,
        "strictly_improved_boundary": 0,
        "worsened_boundary": 0,
        "originally_unchanged_now_over_1mm": 0,
    }
    errors = []
    for r in cases:
        raw, risk = r["input"], r["nominal"] if mode == "nominal" else r["risk"]
        invoke = mode == "always" or (
            mode in ("nominal", "anomaly") and risk is not None and risk > threshold
        )
        m = r["solver"]
        deployed = m["geometry"] if invoke and m["feasible"] else raw
        counts["invoked"] += invoke
        counts["feasible_invocations"] += invoke and m["feasible"]
        counts["unresolved_signal"] += risk is None
        counts["input_failed"] += not raw["checks_pass"]
        counts["input_fails_output_passes"] += (
            not raw["checks_pass"] and deployed["checks_pass"]
        )
        counts["input_passes_output_fails"] += (
            raw["checks_pass"] and not deployed["checks_pass"]
        )
        counts["output_checks_pass"] += deployed["checks_pass"]
        counts["strictly_improved_boundary"] += (
            deployed["mae_mm"] < raw["mae_mm"] - 1e-6
        )
        counts["worsened_boundary"] += deployed["mae_mm"] > raw["mae_mm"] + 1e-6
        counts["originally_unchanged_now_over_1mm"] += deployed[
            "unchanged_now_over_1mm"
        ]
        errors.append(deployed["mae_mm"])
    return {**counts, "mean_boundary_mae_mm": float(np.mean(errors))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("sparse", "clean"):
        for kind in ("records", "predictions", "repairs"):
            ap.add_argument("--" + name + "-" + kind, type=Path, required=True)
    ap.add_argument("--bands", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    bands = training_bands(args.bands, "keyed", include_zero=False)
    rows = {
        k: view(
            *(
                getattr(args, k + "_" + field)
                for field in ("records", "predictions", "repairs")
            ),
            bands,
        )
        for k in ("sparse", "clean")
    }
    if [r["id"] for r in rows["sparse"]] != [r["id"] for r in rows["clean"]]:
        raise ValueError("Different clean and sparse cohorts")
    out = {
        k: {
            mode: endpoints(data, mode)
            for mode in ("raw", "always", "nominal", "anomaly")
        }
        for k, data in rows.items()
    }
    # Match coverage using sparse scores alone. Apply the fixed threshold to the clean twins.
    intended = out["sparse"]["anomaly"]["invoked"]
    scores = np.array(
        [r["nominal"] for r in rows["sparse"] if r["nominal"] is not None]
    )
    thresholds = np.unique(np.r_[0, scores])
    cut = min(
        thresholds, key=lambda t: (abs(int(np.sum(scores > t)) - intended), abs(t - 1))
    )
    out["coverage_matched_nominal"] = {
        "threshold_mm": float(cut),
        "target_sparse_invocations": intended,
        **{k: endpoints(v, "nominal", float(cut)) for k, v in rows.items()},
    }
    out["paired_detection"] = {}
    for name in ("nominal", "risk"):
        diffs = np.array(
            [
                a[name] - b[name]
                for a, b in zip(rows["sparse"], rows["clean"], strict=True)
                if a[name] is not None and b[name] is not None
            ]
        )
        out["paired_detection"][name] = {
            "resolved": len(diffs),
            "sparse_greater": int(np.sum(diffs > 1e-8)),
            "clean_greater": int(np.sum(diffs < -1e-8)),
            "tied": int(np.sum(np.abs(diffs) <= 1e-8)),
        }
    with args.out.open("x") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
