"""Validate paired development scores and summarize only non-identifying metrics."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

METHODS = ("raw", "equal", "predicted", "declared_matched")
PILOT = (*range(1, 13), 53, 291)


def summarize(rows, ranks=PILOT):
    index = {(int(r["rank"]), r["arm"]): r for r in rows}
    if len(index) != len(rows) or set(index) != {
        (i, m) for i in ranks for m in METHODS
    }:
        raise ValueError("Incomplete paired scores")
    for (i, arm), r in index.items():
        base = index[i, "raw"]
        for key in (
            "n_gt",
            "n_pred",
            "matched",
            "unmatched",
            "complete",
            "prompt_delta_mm",
        ):
            if base[key] != r[key]:
                raise ValueError("Scoring correspondence changed")
        if r["status"] not in {
            "ok",
            "missing_reference",
            "generation_rejected",
            "schema_rejected",
            "no_match",
        }:
            raise ValueError("Unknown outcome")
        for k, v in r.items():
            if (
                k not in ("status", "arm")
                and v != ""
                and (not math.isfinite(float(v)) or float(v) < 0)
            ):
                raise ValueError("Invalid measurement")
        if (
            int(r["matched"]) + int(r["unmatched"]) != int(r["n_pred"])
            or int(r["matched"]) > int(r["n_gt"])
            or float(r["max_l1_mm"] or 0) > 10.00001
            or float(r["prompt_delta_mm"] or 0) > 0.051
            or int(r["strict"]) != int(r["complete"]) * int(r["t2"])
            or (r["status"] != "ok" and int(r["t2"]))
            or (
                r["status"] not in ("ok", "no_match")
                and (float(r["f1"]) or float(r["iou"]) or r["cd_mm"])
            )
            or int(r["repair"] or 0) + int(r["harm"] or 0) > int(r["checked"] or 0)
        ):
            raise ValueError("Invalid result")
    out = {}
    for arm in METHODS:
        group = [index[i, arm] for i in ranks]
        cd = [float(r["cd_mm"]) for r in group if r["cd_mm"]]
        out[arm] = {
            "n": len(group),
            "status": dict(Counter(r["status"] for r in group)),
            **{
                k: sum(int(r[k] or 0) for r in group)
                for k in (
                    "n_pred",
                    "n_gt",
                    "matched",
                    "unmatched",
                    "complete",
                    "t2",
                    "strict",
                    "moved",
                    "checked",
                    "repair",
                    "harm",
                    "gather_repair",
                    "gather_harm",
                )
            },
            "iou": mean(float(r["iou"]) for r in group),
            "f1": mean(float(r["f1"]) for r in group),
            "cd_mm": mean(cd) if cd else None,
            "cd_n": len(cd),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--all", action="store_true")
    a = p.parse_args()
    with a.csv.open(newline="") as f:
        print(
            json.dumps(
                summarize(list(csv.DictReader(f)), range(1, 454) if a.all else PILOT),
                indent=2,
            )
        )
