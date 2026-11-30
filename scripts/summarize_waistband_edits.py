"""Summarize paired design-level wins, losses and exact redrafts for each edit."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarize(study):
    groups = defaultdict(list)
    for line in (study / "cases.jsonl").read_text().splitlines():
        case = json.loads(line)
        if "targets" not in case:
            continue
        for delta, arms in case["targets"].items():
            for baseline, action in (
                ("raw_edit", "marked_edit"),
                ("clean_edit", "clean_fit"),
                ("raw_edit", "raw_fit"),
                ("marked_edit", "marked_fit"),
                ("raw_fit", "marked_fit"),
            ):
                if action in arms:
                    groups[(case["group"], delta, baseline, action)].append(
                        (
                            arms[action]["mae"] - arms[baseline]["mae"],
                            arms[baseline]["exact"],
                            arms[action]["exact"],
                        )
                    )
    rows = []
    for (group, delta, baseline, action), values in groups.items():
        difference, before, after = np.transpose(values)
        rows.append(
            dict(
                group=group,
                delta_mm=delta,
                baseline=baseline,
                action=action,
                designs=len(values),
                improved=int(sum(difference < -1e-6)),
                worsened=int(sum(difference > 1e-6)),
                tied=int(sum(abs(difference) <= 1e-6)),
                mean_delta_mm=float(difference.mean()),
                exact_before=int(sum(before)),
                exact_after=int(sum(after)),
            )
        )
    with (study / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    summarize(cli.parse_args().study)
