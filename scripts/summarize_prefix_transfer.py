"""Report paired outcomes once per garment for the independent prefix-code tests."""

import argparse
import csv
from pathlib import Path
from statistics import median


def summarize(results, historical, more=()):
    def load(path):
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        keyed = {(int(r["rank"]), r["arm"]): r for r in rows}
        if len(keyed) != len(rows):
            raise ValueError("Repeated receipt")
        return keyed

    new, old = {}, {}
    included = set()
    for cohort, (result, baseline) in enumerate([(results, historical), *more]):
        if result.resolve() in included or baseline.resolve() in included:
            raise ValueError("A cohort file was supplied twice")
        included.update((result.resolve(), baseline.resolve()))
        a, b = load(result), load(baseline)
        if a.keys() != b.keys() or not a:
            raise ValueError("Mismatched or empty historical commands")
        for (rank, arm), row in a.items():
            new[(cohort, rank), arm] = row
            old[(cohort, rank), arm] = b[rank, arm]
    garments = sorted({i for i, _ in new})
    if set(new) != {(i, a) for i in garments for a in ("plain", "both_1.50")}:
        raise ValueError("Incomplete paired receipts")
    old_pass, new_pass, screened_pass, extra, old_mm, new_mm = [], [], [], [], [], []
    for i in garments:
        two = [new[i, a] for a in ("plain", "both_1.50")]
        for row in two:
            baseline = old[i, row["arm"]]
            if any(
                baseline[x] != row[y]
                for x, y in (
                    ("source_mask", "mask"),
                    ("original_joint", "original"),
                    ("joint", "screened"),
                    ("sent_bytes", "screened_bytes"),
                )
            ):
                raise ValueError("Historical result changed")
        for column in ("old_byte", "new_byte", "screened_bytes", "mask"):
            if two[0][column] != two[1][column]:
                raise ValueError("Author record depends on the future receipt")
        for field, dest in (
            ("original", old_pass),
            ("joint", new_pass),
            ("screened", screened_pass),
        ):
            dest.append(all(r[field] == "1" for r in two))
        extra.append(int(two[0]["screened_bytes"]) - 1)
        old_mm.append(max(float(r["old_edit_mm"]) for r in two))
        new_mm.append(max(float(r["edit_mm"]) for r in two))
    return {
        "garments": len(garments),
        "six": sum(old_pass),
        "prefix": sum(new_pass),
        "screened": sum(screened_pass),
        "screen_extra_bytes": sum(extra),
        "rescued": sum(y and not x for x, y in zip(old_pass, new_pass, strict=True)),
        "lost": sum(x and not y for x, y in zip(old_pass, new_pass, strict=True)),
        "six_peak_edit_mm": max(old_mm),
        "prefix_peak_edit_mm": max(new_mm),
        "median_paired_delta_mm": median(
            y - x for x, y in zip(old_mm, new_mm, strict=True)
        ),
        "increased_edit_mm": sum(
            y > x + 1e-7 for x, y in zip(old_mm, new_mm, strict=True)
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("historical", type=Path)
    parser.add_argument(
        "--also",
        nargs=2,
        type=Path,
        action="append",
        default=[],
        metavar=("RESULTS", "HISTORICAL"),
    )
    a = parser.parse_args()
    for k, v in summarize(a.results, a.historical, a.also).items():
        print(k, v)
