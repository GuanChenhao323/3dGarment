"""Pair geometry-only and declared archive results on an official sleeve-edit cohort."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

ARCHIVE = "external_archive"
METHODS = (
    "always_plain",
    "external_numeric",
    "external_fine",
    "external_coarse",
    ARCHIVE,
)
OUTCOMES = ("repair", "edit", "joint", "registered_joint_sleeves")


def index(path):
    result = defaultdict(dict)
    with path.open(newline="") as file:
        for row in csv.DictReader(file):
            if row["edit_policy"] != "fraction":
                continue
            key = row["history"], int(row["rank"])
            if row["method"] in result[key]:
                raise ValueError("Duplicate result")
            result[key][row["method"]] = row
    if set(result) != {(h, r) for h in ("plain", "gather") for r in range(1, 13)}:
        raise ValueError("Expected the complete balanced official roster")
    return result


def summarize(scores, reference):
    data, old = index(scores), index(reference)
    for key, methods in data.items():
        for method, previous in old[key].items():
            current = methods[method]
            if any(
                current[c] != previous[c]
                for c in (*OUTCOMES, "supported", "target_reach_mm", "source_match")
            ):
                raise ValueError(f"Original comparison changed for {key} {method}")
    for method in METHODS:
        group = [data[k][method] for k in sorted(data)]
        paired = [data[k][ARCHIVE] for k in sorted(data)]
        for row, declared in zip(group, paired, strict=True):
            if (
                row["source_code"]
                and declared["source_code"]
                and len(row["source_code"]) != len(declared["source_code"])
            ):
                raise ValueError("Unequal archive widths")
        yield {
            "method": method,
            "designs": len(group),
            "available_class": sum(r["source_gather"] != "" for r in group),
            "gather_called_plain": sum(
                r["history"] == "gather" and r["source_gather"] == "0" for r in group
            ),
            "plain_called_gather": sum(
                r["history"] == "plain" and r["source_gather"] == "1" for r in group
            ),
            "encoded": sum(bool(r["source_code"]) for r in group),
            "compatible_receiver": sum(int(r["compatible_donor"]) for r in group),
            **{c: sum(int(r[c]) for r in group) for c in OUTCOMES},
            "declared_joint_wins": sum(
                a["joint"] > r["joint"] for r, a in zip(group, paired, strict=True)
            ),
            "declared_joint_losses": sum(
                a["joint"] < r["joint"] for r, a in zip(group, paired, strict=True)
            ),
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scores", "reference", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    rows = list(summarize(args.scores, args.reference))
    with args.out.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
