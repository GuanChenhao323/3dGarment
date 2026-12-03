"""Evaluate copying an earlier printed mark onto the later Carlton guide."""

import argparse
import csv
from pathlib import Path


def table(directory, version, suffix):
    with (directory / f"carlton_{version}{suffix}.csv").open() as stream:
        return {(r["size"], r["ease"]): r for r in csv.DictReader(stream)}


def compare(directory):
    for suffix in ("", "_holdout"):
        old = table(directory, "4.10.0", suffix)
        new = table(directory, "4.10.1", suffix)
        if old.keys() != new.keys():
            raise ValueError("Mismatched published conditions")
        for key, row in new.items():
            source = old[key]
            target = float(row["reference_station_mm"])
            x = float(source["original_station_mm"])
            scale = float(row["guide_length_mm"]) / float(source["guide_length_mm"])
            default = float(old[key[0], "0.01"]["original_station_mm"])
            yield {
                "size": key[0],
                "ease": key[1],
                "cohort": "heldout" if suffix else "development",
                "intact_witness": float(row["inferred_station_error_mm"]),
                "copy_station": abs(x - target),
                "copy_fraction": abs(x * scale - target),
                "default_station": abs(default - target),
                "equal": float(row["equal_station_error_mm"]),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    directory = parser.parse_args().reports
    rows = list(compare(directory))
    with (directory / "carlton_prior_release_baselines.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
