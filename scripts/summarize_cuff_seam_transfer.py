"""Pair the selected wrists with native assembly targets and retain every refusal."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

METRICS = ("exported_width_error_mm", "upper_curve_mm", "lower_curve_mm", "surface_mm")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summarize(folder, grade, geometry):
    arms = ("two_predicted", geometry, "repeat")
    selected = {
        (str(p), s): group
        for p, s, group in json.loads((folder / "selection.json").read_text())
    }
    goals = defaultdict(lambda: {1.0})
    for r in read(grade / "targets.csv"):
        if r["available"] == "1":
            goals[r["position"]].add(float(r["change"]))
    cases = defaultdict(dict)
    receipts = {}
    for r in read(folder / "curves.csv"):
        key = r["position"], r["side"]
        if selected[key] != r["repair_state"]:
            raise ValueError("Unexpected selection")
        if not r["change"] and r["failure"]:
            receipts[key] = r["failure"]
            continue
        group = cases[key + (float(r["change"]),)]
        if r["method"] in group:
            raise ValueError("Duplicate method")
        group[r["method"]] = r
    expected = {(p, s, c) for p, s in selected for c in goals[p]}
    if set(cases) != {k for k in expected if k[:2] not in receipts}:
        raise ValueError("Incomplete assembly roster")
    trace = []
    for p, s, c in sorted(expected):
        if (p, s) in receipts:
            rows = {}
            failure = receipts[p, s]
        else:
            rows = cases[p, s, c]
            failure = rows.get("target", {}).get("failure", "")
            if not failure and set(rows) != set(arms):
                raise ValueError("Incomplete assembly arms")
        for m in METRICS:
            row = {
                "position": p,
                "side": s,
                "repair_state": selected[p, s],
                "change": c,
                "metric": m,
                "target_or_receipt_failure": failure,
            }
            for arm in arms:
                result = rows.get(arm, {})
                row[arm] = result.get(m, "")
                row[arm + "_failure"] = result.get("failure", "")
            trace.append(row)
    results = []
    for state in sorted(set(selected.values())):
        for phase in ("repair", "edit"):
            for m in METRICS:
                rs = [
                    r
                    for r in trace
                    if r["repair_state"] == state
                    and r["metric"] == m
                    and (r["change"] == 1.0) == (phase == "repair")
                ]
                good = [r for r in rs if all(r[arm] != "" for arm in arms)]
                by_design = defaultdict(list)
                for r in good:
                    by_design[r["position"]].append(r)
                scores = {
                    arm: mean(
                        mean(float(r[arm]) for r in v) for v in by_design.values()
                    )
                    if good
                    else ""
                    for arm in arms
                }
                results.append(
                    {
                        "repair_state": state,
                        "phase": phase,
                        "metric": m,
                        "expected_wrists_x_edits": len(rs),
                        "paired": len(good),
                        "paired_designs": len(by_design),
                        "failed_target_or_arm": sum(
                            bool(r["target_or_receipt_failure"])
                            or any(r[a + "_failure"] for a in arms)
                            for r in rs
                        ),
                        "model_closer": sum(
                            float(r[arms[0]]) + 1e-6 < float(r[arms[1]]) for r in good
                        ),
                        "geometry_closer": sum(
                            float(r[arms[1]]) + 1e-6 < float(r[arms[0]]) for r in good
                        ),
                        **scores,
                    }
                )
    return results, trace


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("grade", type=Path)
    cli.add_argument(
        "--geometry",
        choices=("four_measured", "eight_measured"),
        default="four_measured",
    )
    a = cli.parse_args()
    for name, rows in zip(
        ("summary", "trace"), summarize(a.folder, a.grade, a.geometry), strict=True
    ):
        with (a.folder / (name + ".csv")).open("x", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
