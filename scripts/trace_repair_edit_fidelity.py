"""Link a verified reduction in repair error to the independently edited clean outline."""

import argparse
import json
from pathlib import Path

import numpy as np
from score_repair_chain import paired
from trace_sparse_repairs import by_id


def measure(row, raw):
    arm = row["arms"].get("localized", {})
    passed = bool(arm.get("repair_then_edit"))
    improved = passed and arm["pre_edit_geometry"]["mae_mm"] < raw["mae_mm"] - 1e-6
    valid = improved and row["clean_edit"]["propagated"]
    return {
        "chain": passed,
        "strict_repair_then_edit": improved,
        "reference_available": bool(row["clean_edit"]["propagated"]),
        "edited_mae_mm": arm["clean_reference_mae_5_mm"] if valid else None,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("shape", "original", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--raw", type=Path, nargs=2, required=True)
    p.add_argument(
        "--compare-partner",
        action="store_true",
        help="Compare the attributed partner target to the original conditional target",
    )
    p.add_argument(
        "--rules",
        nargs="+",
        choices=("model", "length", "equal"),
        default=["model", "length", "equal"],
    )
    a = p.parse_args()
    if len(set(a.rules)) != len(a.rules) or "model" not in a.rules:
        p.error("Expected distinct policies including the model")
    first, rest = [by_id(f) for f in a.raw]
    if len(first) != 12 or len(rest) != 488 or first.keys() & rest.keys():
        raise ValueError("Expected the original 500 distinct repair geometries")
    raw = first | rest
    cases = {}
    reference = None
    for kind, base in (("shape", a.shape), ("original", a.original)):
        for rule in a.rules:
            rows = by_id(base / (rule + "_324.jsonl"))
            if len(rows) != 324 or [i for i in raw if i in rows] != list(rows):
                raise ValueError("Inconsistent edit roster")
            check = [(i, r["clean_edit"]) for i, r in rows.items()]
            if reference is not None and check != reference:
                raise ValueError("Different clean reference edits")
            reference = check
            for gid, r in rows.items():
                expected = (
                    "conditional" if kind == "shape" or a.compare_partner else None
                )
                partner = (
                    "attributed" if kind == "shape" and a.compare_partner else None
                )
                if (
                    r.get("shape_prior") != expected
                    or r.get("partner_method") != partner
                ):
                    raise ValueError("Unexpected solver target")
                cases.setdefault(gid, {})[kind + "_" + rule] = measure(
                    r, raw[gid]["raw"]
                )
    draws = np.random.default_rng(0).integers(324, size=(5000, 324))
    summary = {}
    decisions = {}
    for name in next(iter(cases.values())):
        trials = [r[name] for r in cases.values()]
        # Infinite error here denotes absence of a certified chain for an all-roster count.
        err = np.array(
            [
                np.inf if r["edited_mae_mm"] is None else r["edited_mae_mm"]
                for r in trials
            ]
        )
        tests = {
            "chain": np.array([r["chain"] for r in trials]),
            "strict_repair_then_edit": np.array(
                [r["strict_repair_then_edit"] for r in trials]
            ),
            "also_clean_editable": np.isfinite(err),
        }
        for tol in (0.1, 0.25, 0.5, 1.0):
            tests[f"also_edited_mae_le_{tol}_mm"] = err <= tol
        decisions[name] = (tests, err)
        summary[name] = {k: int(v.sum()) for k, v in tests.items()}
    comparisons = {}
    tests, err = decisions["shape_model"]
    for name in ("original_model", *["shape_" + r for r in a.rules if r != "model"]):
        ctl, other_err = decisions[name]
        match = np.isfinite(err) & np.isfinite(other_err)
        d = err[match] - other_err[match]
        comparisons[name] = {
            "model_minus_control": {
                k: paired(v, ctl[k], draws) for k, v in tests.items()
            },
            "common_reference_eligible": len(d),
            "lower_edited_mae": int((d < -1e-6).sum()),
            "higher_edited_mae": int((d > 1e-6).sum()),
            "mean_delta_mm_on_common": float(d.mean()) if len(d) else None,
        }
    with a.out.open("x") as f:
        json.dump(
            {
                "n": len(cases),
                "partner_vs_conditional": a.compare_partner,
                "counts": summary,
                "comparisons": comparisons,
                "cases": cases,
            },
            f,
            indent=2,
            allow_nan=False,
        )


if __name__ == "__main__":
    main()
