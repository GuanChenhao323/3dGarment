"""Pair future edits by design, wrist and direction and trace exclusive first-stage repairs."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(folder, comparator="four_measured"):
    with (folder / "targets.csv").open() as f:
        ledger = list(csv.DictReader(f))
    avail = {(r["position"], r["change"]) for r in ledger if r["available"] == "1"}
    with (folder / "cases.csv").open() as f:
        rows = list(csv.DictReader(f))
    expected = {(p, s, c) for p, c in avail for s in ("left", "right")}
    arms = defaultdict(dict)
    for r in rows:
        k = r["position"], r["side"], r["change"]
        if k in arms[r["method"]]:
            raise ValueError("Repeated counterfactual")
        arms[r["method"]][k] = r
    if (
        len(ledger) != 2 * len({r["position"] for r in ledger})
        or (set(arms) - {"eight_measured"})
        != {
            "untouched",
            "four_measured",
            "two_predicted",
            "mixed_model",
            "mixed_declared",
        }
        or any(set(a) != expected for a in arms.values())
    ):
        raise ValueError("Incomplete frozen cases")
    summary = []
    events = defaultdict(list)
    for method, rs in arms.items():
        vals = defaultdict(list)
        outlines = defaultdict(list)
        deltas = defaultdict(list)
        collateral = defaultdict(list)
        counts = Counter()
        for k, r in rs.items():
            ref = arms[comparator][k]
            x = float(r["edit_error_mm"])
            y = float(ref["edit_error_mm"])
            repaired = float(r["repair_error_mm"]) <= 6
            vals[k[0]].append(x)
            outlines[k[0]].append(float(r["edit_outline_mm"]))
            deltas[k[0]].append(x - y)
            if r["lower_ratio_error"]:
                collateral[k[0]].append(float(r["lower_ratio_error"]))
            counts.update(
                edit_pass=int(x <= 6),
                joint_pass=int(x <= 6 and repaired),
                edit_failed=int(bool(r["edit_failure"])),
            )
            if method == "two_predicted":
                raw = float(r["initial_error_mm"]) <= 6
                geom = float(ref["repair_error_mm"]) <= 6
                population = ("intact" if raw else "broken") + (
                    "_both_valid"
                    if repaired and geom
                    else "_model_only_valid"
                    if repaired
                    else "_geometry_only_valid"
                    if geom
                    else "_both_invalid"
                )
                events[population].append((k, x, y))
        wrists = {(k[0], k[1]): r for k, r in rs.items()}
        restored = sum(
            float(r["initial_error_mm"]) > 6 >= float(r["repair_error_mm"])
            for r in wrists.values()
        )
        injured = sum(
            float(r["initial_error_mm"]) <= 6 < float(r["repair_error_mm"])
            for r in wrists.values()
        )
        delta = np.array([mean(x) for x in deltas.values()])
        limits = np.quantile(
            np.random.default_rng(20261201)
            .choice(delta, (10000, len(delta)), replace=True)
            .mean(1),
            [0.025, 0.975],
        )
        summary.append(
            dict(
                method=method,
                designs=len(vals),
                targets=len(rs),
                repair_restored=restored,
                repair_injured=injured,
                repair_abstentions=sum(
                    bool(r["repair_abstention"]) for r in wrists.values()
                ),
                unavailable_directions=len(ledger) - len(avail),
                **counts,
                width_mae_mm=mean(map(mean, vals.values())),
                outline_mm=mean(map(mean, outlines.values())),
                flounced_designs=len(collateral),
                lower_ratio_error=mean(map(mean, collateral.values()))
                if collateral
                else "",
                **{
                    "minus_four_mm"
                    if comparator == "four_measured"
                    else "minus_eight_mm": delta.mean()
                },
                lo95=limits[0],
                hi95=limits[1],
            )
        )
    traces = []
    for state, items in sorted(events.items()):
        traces.append(
            {
                "repair_state": state,
                "designs": len({k[0] for k, _, _ in items}),
                "wrists": len({k[:2] for k, _, _ in items}),
                "targets": len(items),
                "model_pass": sum(x <= 6 for _, x, _ in items),
                "geometry_pass": sum(y <= 6 for _, _, y in items),
                "model_only_pass": sum(x <= 6 < y for _, x, y in items),
                "geometry_only_pass": sum(y <= 6 < x for _, x, y in items),
                "model_mae_mm": mean(x for _, x, _ in items),
                "geometry_mae_mm": mean(y for _, _, y in items),
            }
        )
    return summary, traces


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--reference",
        choices=("four_measured", "eight_measured"),
        default="four_measured",
    )
    args = parser.parse_args()
    s, t = summarize(args.folder, args.reference)
    suffix = "_vs_eight" if args.reference == "eight_measured" else ""
    write(args.folder / f"summary{suffix}.csv", s)
    write(args.folder / f"transitions{suffix}.csv", t)
