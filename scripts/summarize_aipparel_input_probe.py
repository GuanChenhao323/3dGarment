"""Match effective AIpparel inputs and numeric curve parameters to native seam changes."""

import argparse
import csv
import json
from pathlib import Path


def summarize(probe):
    changes = json.loads((probe / "measurements.json").read_text())["measurements"]
    rows = json.loads((probe / "audit/preflight.json").read_text())["rows"]
    scores = {(r["history"], r["rank"], r["mode"]): r for r in rows}
    if len(scores) != len(rows):
        raise ValueError("Duplicate preflight entry")
    for r in changes:
        key = (r["history"], r["rank"])
        status = r.get("status", "scored")
        result = {
            "history": key[0],
            "rank": key[1],
            "status": status,
            **{
                k: r.get(k)
                for k in ("before_mm", "after_mm", "change_mm", "mate_change_mm")
            },
            "identical_model_input": None,
            "different_curve_tensor": None,
            "gap_above_6mm": None,
        }
        if status == "scored":
            a, b = [scores.pop((*key, mode)) for mode in ("intact", "changed_handle")]
            result.update(
                identical_model_input=int(
                    a["evaluate_arguments"] == b["evaluate_arguments"]
                ),
                different_curve_tensor=int(
                    a["curve_parameters"] != b["curve_parameters"]
                ),
                gap_above_6mm=int(abs(r["change_mm"]) > 6),
            )
        yield result
    if scores:
        raise ValueError("Unmatched encoder row")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    rows = list(summarize(a.probe))
    with a.out.open("x", newline="") as file:
        w = csv.DictWriter(file, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
