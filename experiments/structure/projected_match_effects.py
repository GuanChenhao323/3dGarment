"""Account for paired T2 and signed effects by initial geometric match."""

import argparse
import csv
import sys
from pathlib import Path

from experiments.structure import grade_projected_closure as grade

RECEIPT = "af528f4c4ea873f3feb195fbceff74eccd1bf075cae3059afe22706be2e6b0a4"
FIELDS = ("t2", "signed_verified", "signed_joint")


def summarize(rows):
    for selected in ("both", "predicted", "equal", "neither"):
        cases = []
        for p, e in rows:
            group = (
                "both"
                if p["complete"] and e["complete"]
                else "predicted"
                if p["complete"]
                else "equal"
                if e["complete"]
                else "neither"
            )
            if group == selected:
                cases.append((p, e))
        row = {"initial_match": selected, "n": len(cases)}
        for k in FIELDS:
            row[k + "_both"] = sum(bool(p[k] and e[k]) for p, e in cases)
            row[k + "_gain"] = sum(p[k] > e[k] for p, e in cases)
            row[k + "_loss"] = sum(p[k] < e[k] for p, e in cases)
        yield row


def run(root):
    old = grade.old
    folder = root / grade.STUDY
    idx = old.bind(folder, RECEIPT)
    rows = []
    for i in range(1, 501):
        z = old.checked(folder, idx, i)["scores"]
        rows.append((z["predicted"], z["equal"]))
    report = list(summarize(rows))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(report[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(**vars(parser.parse_args()))
