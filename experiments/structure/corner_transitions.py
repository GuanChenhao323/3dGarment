"""Count matched transitions after sealing the corner generator scores."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_corner_requests as grade

REFERENCE = "coupled_image"
OTHERS = ("free_image", "late_image", "coupled_mode", "coupled_equal")
RECEIPT = "839370e8531671c83968e8756db59c8c8c545dc6ba7289c0f6ca55242b1edcc4"


def outcome(v):
    a, b = v["raw"], v["final"]
    if (
        not a["valid"]
        or not b["valid"]
        or a["complete"] != b["complete"]
        or b["t1_fail"] > a["t1_fail"]
    ):
        raise ValueError("Changed release")
    return {
        "cut": "remains" if b["t1_fail"] else "cleared" if a["t1_fail"] else "clean",
        "t2": "partial"
        if b["t2"] and not b["complete"]
        else "complete"
        if b["t2"]
        else "failed",
        "program": "joint"
        if b["joint"]
        else "execution"
        if b["full_rule"]
        else "instruction"
        if b["complete"]
        else "unmatched",
    }


def run(root):
    folder = root / grade.STUDY
    src = grade.store.old.bind(folder, RECEIPT)
    if read(folder / "protocol.json")["code"] != digest(Path(grade.__file__)):
        raise ValueError("Changed source")
    counts = Counter()
    bad = Counter()
    for i in range(1, 501):
        v = grade.store.old.checked(folder, src, i)
        s = v["scores"]
        b = outcome(s[REFERENCE])
        for control in OTHERS:
            a = outcome(s[control])
            for k in a:
                counts[control, k, a[k], b[k]] += 1
        for m in (REFERENCE, *OTHERS):
            z = s[m]["final"]
            if z["full_rule"] and not z["joint"]:
                bad[m] += 1
    if bad[REFERENCE] or bad["coupled_mode"]:
        raise ValueError("Wrong ceiling")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("control", "metric", "original", "coupled", "n"))
    for k, n in sorted(counts.items()):
        out.writerow((*k, n))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
