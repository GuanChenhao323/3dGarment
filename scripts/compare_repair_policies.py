"""Compare fully paired post-pilot repair policies, including rejections and collateral motion."""

import argparse
import json
from pathlib import Path

import numpy as np
from score_localized_repairs import metrics
from trace_sparse_repairs import by_id


def summarize(rows):
    result = metrics(rows)
    result["n"] = len(rows)
    result["feasible"] = sum(r["feasible"] for r in rows)
    result["checker_fail_after_feasible"] = sum(
        r["feasible"] and not r["joint"] for r in rows
    )
    result["decode_or_solver_error"] = sum("failure" in r for r in rows)
    return result


def comparison(left, right):
    n = len(left)
    rng = np.random.default_rng(0)
    draws = rng.integers(n, size=(5000, n))
    out = {}
    for metric in ("joint", "preserved_joint", "mae_mm"):

        def vector(rows, name):
            return np.array(
                [
                    r["geometry"]["mae_mm"] if name == "mae_mm" else r[name]
                    for r in rows
                ],
                dtype=float,
            )

        d = vector(left, metric) - vector(right, metric)
        out[metric] = {
            "diff": float(d.mean()),
            "ci95": np.percentile(d[draws].mean(axis=1), [2.5, 97.5]).tolist(),
            "increased": int(np.sum(d > 0)),
            "decreased": int(np.sum(d < 0)),
        }
    both = [
        (a, b)
        for a, b in zip(left, right, strict=True)
        if a["feasible"] and b["feasible"]
    ]
    out["both_feasible"] = len(both)
    if both:
        out["both_feasible_mae_change_mm"] = float(
            np.mean(
                [a["geometry"]["mae_mm"] - b["geometry"]["mae_mm"] for a, b in both]
            )
        )
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oracle", type=Path, required=True)
    ap.add_argument(
        "--arm", nargs=2, action="append", required=True, metavar=("NAME", "JSONL")
    )
    ap.add_argument(
        "--compare", nargs=2, action="append", required=True, metavar=("LEFT", "RIGHT")
    )
    ap.add_argument("--view", choices=("sparse", "clean"), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--measure",
        nargs=2,
        action="append",
        default=[],
        metavar=("NAME", "ARM_KEY"),
        help="Select an arm key for the named input; default group_l1_0.98",
    )
    args = ap.parse_args()
    keys = dict(args.measure)
    if set(keys) - {name for name, _ in args.arm}:
        ap.error("Unrecognized input name in --measure")
    oracle = by_id(args.oracle)
    ids = list(oracle)[12:]
    if len(ids) != 488:
        raise ValueError("Incomplete reference")
    arms = {}
    for name, path in args.arm:
        records = by_id(Path(path))
        if name in arms or list(records) != ids:
            raise ValueError("Duplicate arm or mismatched cohort")
        entries = []
        for gid, row in records.items():
            raw = row["raw"]
            if args.view == "sparse" and raw != oracle[gid]["raw"]:
                raise ValueError("Sparse geometries differ")
            if args.view == "clean" and (
                raw["mae_mm"] != 0
                or raw["checks_pass"] != oracle[gid]["clean"]["checks_pass"]
            ):
                raise ValueError("Clean reference differs")
            m = row["arms"][keys.get(name, "group_l1_0.98")]
            entries.append(
                {
                    **m,
                    "preserved_joint": m["joint"]
                    and m["geometry"]["mae_mm"] <= raw["mae_mm"] + 1e-6,
                }
            )
        arms[name] = entries
    out = {}
    for stratum, flag in (
        ("all", None),
        ("clean_passes", True),
        ("clean_fails", False),
    ):
        idx = [
            i
            for i, g in enumerate(ids)
            if flag is None or oracle[g]["clean"]["checks_pass"] == flag
        ]
        grouped = {k: [v[i] for i in idx] for k, v in arms.items()}
        out[stratum] = {
            "arms": {k: summarize(v) for k, v in grouped.items()},
            "paired": {
                a + "_minus_" + b: comparison(grouped[a], grouped[b])
                for a, b in args.compare
            },
        }
    with args.out.open("x") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
