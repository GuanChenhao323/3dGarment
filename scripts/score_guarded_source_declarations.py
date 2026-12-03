"""Replay whether querying the source designer at rounding ambiguity would change an archived handoff."""

import argparse
import csv
from pathlib import Path

from sleeve_source_seam_measurements import guarded_class
from test_shared_sleeve_reach_families import save


def table(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def run(a):
    out = []
    readings = table(a.readings)
    tests = table(a.release_scores) if a.release_scores else []
    indexed = {
        (int(t["rank"]), t["history"], t["receipt"], t["method"]): t for t in tests
    }
    if len(indexed) != len(tests):
        raise ValueError("Duplicate scored handoff")
    for x in readings:
        if x["measure"] != "full" or float(x["round_mm"]) != 0.1:
            continue
        n = int(x["rank"])
        truth = bool(int(x["gather"]))
        value = float(x["mean_excess_mm"])
        auto = guarded_class(value, int(x["segments"]))
        asked = auto is None
        final = truth if asked else auto
        row = {
            "rank": n,
            "source": x["source"],
            "gather": int(truth),
            "mean_mm": round(value, 6),
            "uncertainty_mm": int(x["segments"]) / 40,
            "asked": int(asked),
            "fine_correct": int((round(value * 40) > 2) == truth),
            "guarded_correct": int(final == truth),
        }
        # The conditional reader and repair are identical to the previously executed source method.
        for view in ("plain", "gather"):
            row[view + "_repair_edit"] = None
            row[view + "_kept"] = None
            if tests and x["source"] in ("released_gather", "plain"):
                h = "gather" if truth else "plain"
                policy = "declared" if asked else "fine"
                test = indexed[n, h, view, policy]
                if int(test["supported"]) and bool(int(test["selected"])) != final:
                    raise ValueError(
                        "Selected action inconsistent with archived source decision"
                    )
                row[view + "_repair_edit"] = int(test["joint"])
                row[view + "_kept"] = int(test["kept"])
        out.append(row)
    if {x["source"] for x in out} != {"plain", "gather", "released_gather"} or len(
        out
    ) != 3 * len({x["rank"] for x in out}):
        raise ValueError("Incomplete source panels")
    if tests and {int(t["rank"]) for t in tests} != {x["rank"] for x in out}:
        raise ValueError("Different cohorts")
    save(a.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("readings", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--release-scores", type=Path)
    run(p.parse_args())
