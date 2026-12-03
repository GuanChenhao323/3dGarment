"""Replace the authored midpoint answer by a measurement from the intact archived cut."""

import argparse
import csv
import math
from bisect import bisect_right
from collections import defaultdict
from pathlib import Path

from compare_frozen_sleeve_questions import read


def readings(native, truth, bits):
    if bits:
        if not 1.0 <= native <= 1.2:
            raise ValueError("Archived reading outside the registered range")
        for cost in range(5):
            cells = 2**cost
            bounds = [1 + i / (5 * cells) for i in range(cells + 1)]
            index = min(bisect_right(bounds, native) - 1, cells - 1)
            lo, hi = bounds[index : index + 2]
            center = (lo + hi) / 2
            yield f"center{cost}", center, center, center
            yield f"cell{cost}", center, lo, hi
        return
    for source, step, interval in (
        ("source", 0, False),
        ("archive", 0, False),
        ("round01", 0.01, False),
        ("guard01", 0.01, True),
        ("round05", 0.05, False),
        ("guard05", 0.05, True),
    ):
        center = truth if source == "source" else native
        if step:
            center = step * math.floor(center / step + 0.5)
        half = step / 2 if interval else 0
        yield source, center, max(1.0, center - half), min(1.2, center + half)


def run(question_file, output, bits=False):
    groups = defaultdict(dict)
    for row in read(question_file):
        key = (row["block"], int(row["rank"]), row["view"])
        if row["mode"] in groups[key]:
            raise ValueError("Duplicate executed policy")
        groups[key][row["mode"]] = row
    if not groups:
        raise ValueError("Expected scored receipts")
    views = {k[2] for k in groups}
    cases = {(b, n) for b, n, v in groups}
    if "archived" not in views or len(groups) != len(views) * len(cases):
        raise ValueError("Missing matched archived cut or receipt")
    results = []
    for (b, n, v), rows in groups.items():
        native = float(groups[b, n, "archived"]["keep"]["observed"])
        record = rows["midpoint_question"]
        current = float(record["observed"])
        eligible = bool(int(record["eligible"]))
        width = float(record["width"]) if eligible else current
        threshold = (width + current) / 2
        sign = 1 if width > current else -1

        def choose(lo, hi, eligible=eligible, threshold=threshold, sign=sign):
            return (
                eligible and min((lo - threshold) * sign, (hi - threshold) * sign) > 0
            )

        truth = float(record["truth"])
        baseline = choose(truth, truth)
        if baseline != bool(int(record["used_width"])):
            raise ValueError("Authored binary choice failed replay")
        for source, center, lo, hi in readings(native, truth, bits):
            use = choose(lo, hi)
            if source.startswith("cell") and use and not choose(native, native):
                raise ValueError("Interval vote disagrees with the archived reading")
            score = rows["width" if use else "keep"]
            if source == "source" and any(
                score[k] != record[k] for k in ("repair", "edit", "joint")
            ):
                raise ValueError("Authored execution failed replay")
            results.append(
                {
                    "block": b,
                    "rank": n,
                    "view": v,
                    "source": source,
                    "archive_ratio": native,
                    "truth": truth,
                    "center": center,
                    "midpoint": threshold if eligible else "",
                    "eligible": int(eligible),
                    "used_width": int(use),
                    "changed": int(use != baseline),
                    "repair": score["repair"],
                    "edit": score["edit"],
                    "joint": score["joint"],
                }
            )
    with output.open("x", newline="") as fp:
        writer = csv.DictWriter(fp, results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("questions", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--bits",
        action="store_true",
        help="Use fixed-width archival cells from zero to four bits",
    )
    a = p.parse_args()
    run(a.questions, a.output, a.bits)
