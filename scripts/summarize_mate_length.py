"""Reconcile two independent passes, then bootstrap designs rather than individual stitches."""

import argparse
import csv
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from probe_mate_length import METHODS

PREDICTORS = (*METHODS, "clip", "vote", "band", "typed_clip", "declared_clip")
KINDS = ("all", "seam_equal", "ease", "gather")


def table(path):
    with path.open() as f:
        return [
            {
                k: v if k == "kind" else float(v) if k.endswith("_mae") else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def reconcile(first, second):
    if not len(first) == len(second) or len(first) not in (128, 2000):
        raise ValueError("Expected pilot or complete validation")
    for i, (a, b) in enumerate(zip(first, second, strict=True)):
        if (a["rank"], a["kind"]) != (i // 4 + 1, KINDS[i % 4]) or any(
            a[k] != b[k] for k in a.keys() & b.keys()
        ):
            raise ValueError("Original controls changed")
        if sum(a["level" + str(j)] for j in range(4)) != a["n"]:
            raise ValueError("Missing search result")
        for m in PREDICTORS:
            hit, valid, both, fix, harm = [
                b[m + "_" + s] for s in ("hit", "valid", "both", "fix", "harm")
            ]
            if (
                not 0 <= both <= min(hit, valid) <= max(hit, valid) <= a["n"]
                or both != b["direct_both"] + fix - harm
            ):
                raise ValueError("Invalid joint count")
        if i % 4 == 0:
            for k, v in b.items():
                if (
                    k not in ("rank", "kind", "seen", "stitches")
                    and not k.endswith("_mae")
                    and v != sum(x[k] for x in second[i + 1 : i + 4])
                ):
                    raise ValueError("Missing relation class")
    return second


def describe(group, predictors=PREDICTORS, baseline="direct"):
    enrolled = len(group)
    group = [r for r in group if r["n"]]
    n = sum(r["n"] for r in group)
    if not n:
        return []
    arr = np.array(
        [
            [(r[m + "_both"] - r[baseline + "_both"]) / r["n"] for m in predictors]
            for r in group
        ]
    )
    rng = np.random.default_rng(1212)
    means = arr.mean(axis=0)
    samples = np.concatenate(
        [
            arr[rng.integers(len(group), size=(100, len(group)))].mean(axis=1)
            for _ in range(100)
        ]
    )
    lo, hi = np.percentile(samples, [2.5, 97.5], axis=0)
    return [
        {
            "method": m,
            "enrolled": enrolled,
            "designs": len(group),
            "seams": n,
            **{
                k: sum(r[m + "_" + k] for r in group)
                for k in ("hit", "valid", "both", "large", "fix", "harm")
            },
            "mae_um": round(sum(r[m + "_mae"] for r in group) * 1000 / n),
            "gain_ppm": round(means[i] * 1e6),
            "lo_ppm": round(lo[i] * 1e6),
            "hi_ppm": round(hi[i] * 1e6),
        }
        for i, m in enumerate(predictors)
    ]


def run(first, second, out):
    a, b = [read(d / "protocol.json") for d in (first, second)]
    if any(
        a[k] != b[k] for k in ("inputs", "geometry", "neighbors", "support")
    ) or read(first / "training.json") != read(second / "training.json"):
        raise ValueError("Different inputs")
    old, new = [table(d / "results.csv") for d in (first, second)]
    data = reconcile(old, new)
    eligibility = {
        k: sum(r[k] for r in old if r["kind"] == "all")
        for k in (
            "stitches",
            "n",
            "level0",
            "level1",
            "level2",
            "level3",
            "typed_supported",
            "inferred_category",
            "zero_anchor",
            "zero_target",
        )
    }
    if len(data) == 2000 and (
        eligibility["stitches"] != 14266 or sum(r["seen"] == 0 for r in data) != 444
    ):
        raise ValueError("Mismatched cohort")
    results = []
    for support, code in (("total", None), ("seen", 1), ("unseen", 0)):
        for kind in KINDS:
            group = [
                r
                for r in data
                if r["kind"] == kind and (code is None or r["seen"] == code)
            ]
            results.extend(
                {"support": support, "kind": kind, **r} for r in describe(group)
            )
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "inputs": [digest(d / "results.csv") for d in (first, second)],
            "code": digest(Path(__file__)),
            "eligibility": eligibility,
            "seed": 1212,
            "draws": 10000,
        },
    )
    with (out / "summary.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(results)
    print(eligibility)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("first", "second", "out"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
