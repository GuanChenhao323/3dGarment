"""Check CSV geometry fields against solver.json; does not recompute geometry."""
import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path
from verify_simulation_summary import CASES, require

def verify(root, summary):
    with summary.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    expected_keys = {(c, str(i)) for c in CASES for i in (1, 2, 3)}
    require(len(rows) == 24, "Expected 24 rows")
    seen = set()
    cache = {}
    checked = 0
    for row in rows:
        case = row["case"]
        key = (case, row["repeat"])
        require(key in expected_keys, f"Unexpected case/repeat: {key}")
        require(key not in seen, f"Duplicate case/repeat: {key}")
        seen.add(key)
        if case not in cache:
            cache[case] = json.loads(
                (root / case / "solver.json").read_text(encoding="utf-8")
            )
        meta = cache[case]
        fields = {
            "solver_accepted": meta["solver_accepted"],
            "solver_reason": meta["solver_reason"],
            "geometry_error_mean_mm": meta["output_error_to_clean_mm"]["mean"],
            "geometry_error_max_mm": meta["output_error_to_clean_mm"]["max"],
            "movement_max_mm": meta["movement_mm"]["max"],
        }
        for field, value in fields.items():
            actual = row[field]
            if field in ("solver_accepted", "solver_reason"):
                same = actual == ("" if value is None else str(value))
            else:
                a, b = Decimal(actual), Decimal(str(value))
                same = a.is_finite() and b.is_finite() and a == b
            require(same, f"{key}: {field}: CSV={actual}, source={value}")
            checked += 1
    require(seen == expected_keys, "Missing case/repeat combinations")
    print(f"PASS: {len(rows)} rows, {checked} geometry fields match.")
    print(f"Sources: {len(cache)} solver.json files reused across repeats.")
    print("This checks recorded values; it does not recompute geometry.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--summary", required=True, type=Path)
    args = p.parse_args()
    try:
        verify(args.root, args.summary)
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as e:
        p.exit(1, f"FAIL: {e}\n")

if __name__ == "__main__":
    main()
