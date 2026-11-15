"""Verify the 24-run simulation summary against original JSON reports.

Uses only the Python standard library. Solver/geometry columns are
outside this check. Success means transcription consistency, not
simulation quality or independent verification of metric algorithms.
"""
import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

CASES = (
    "000_bodice_clean_0_0", "004_bodice_raw_0_5",
    "005_bodice_correct_0_5", "006_bodice_wrong_0_5",
    "019_ease_clean_0_0", "023_ease_raw_0_5",
    "024_ease_correct_0_5", "025_ease_wrong_0_5",
)
FIELDS = {
    "frames": ("convergence", "frames_simulated"),
    "first_static_frame": ("convergence", "static_frame"),
    "seam_mean_mm": ("seam_alignment", "mean_mm"),
    "seam_max_mm": ("seam_alignment", "max_mm"),
    "self_intersections": ("penetration", "self_intersecting_edges"),
    "body_midpoints_inside": ("penetration", "body_edge_midpoints_inside"),
    "body_midpoints_beyond_margin": (
        "penetration", "body_edge_midpoints_beyond_margin"
    ),
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def verify(root, summary):
    with summary.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == 24, f"Expected 24 rows, got {len(rows)}")
    expected = {(case, str(i)) for case in CASES for i in (1, 2, 3)}
    seen = set()
    checked = 0

    for row in rows:
        key = (row["case"], row["repeat"])
        require(key in expected, f"Unexpected case/repeat: {key}")
        require(key not in seen, f"Duplicate case/repeat: {key}")
        seen.add(key)
        directory = root / f"{key[0]}_repeat{key[1]}"
        files = list(directory.glob("*.report.json"))
        require(len(files) == 1, f"Expected one report: {directory}")
        report = json.loads(files[0].read_text(encoding="utf-8"))
        require(report["convergence"]["frames_simulated"] == 2400,
                f"Run did not reach 2400 frames: {key}")

        for column, (section, field) in FIELDS.items():
            actual = report[section][field]
            value = row[column]
            if actual is None:
                require(value == "", f"{key}: {column} should be empty")
            else:
                a, b = Decimal(str(actual)), Decimal(value)
                require(a.is_finite() and b.is_finite(),
                        f"{key}: non-finite {column}")
                require(a == b,
                        f"{key}: {column}: report={actual}, CSV={value}")
            checked += 1

    require(seen == expected, "Missing case/repeat combinations")
    print(f"PASS: {len(rows)} runs, {checked} simulation values match.")
    print("Solver and geometry columns were not checked.")
    print("This verifies transcription, not simulation quality.")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    try:
        verify(args.root, args.summary)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as e:
        parser.exit(1, f"FAIL: {e}\n")

if __name__ == "__main__":
    main()
