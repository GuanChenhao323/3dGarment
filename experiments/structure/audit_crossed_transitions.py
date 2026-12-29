"""Identify outcome changes per design after the crossed grade has been sealed."""

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_cross_reader as grade


def outcome(s):
    if s["generation_rejected"]:
        return "generation"
    if not s["valid"]:
        return "projection"
    if not s["complete"]:
        return "partial"
    if not s["full_rule"]:
        return "command"
    if s["over"]:
        return "residual"
    if s["t1_fail"]:
        return "cut"
    if not s["stable_cut"]:
        return "rematch"
    if not s["t2"]:
        return "t2"
    if not s["self_pass"]:
        return "self"
    return "joint"


def inspect(root, receipt):
    folder = root / grade.STUDY
    if read(folder / "protocol.json")["code"] != digest(Path(grade.__file__)):
        raise ValueError("Grading code changed")
    files = grade.store.old.bind(folder, receipt)
    counts = Counter()
    totals = Counter()
    for i in range(1, 501):
        row = grade.store.old.checked(folder, files, i)
        for arm, z in row["scores"].items():
            a, b, c = [z[k] for k in ("mode", "attach_image", "image")]
            if a["verified"] != b["verified"] or b["full_rule"] != c["full_rule"]:
                raise ValueError("Invalid intervention")
            labels = tuple(map(outcome, (a, b, c)))
            if any(
                int(k == "joint") != s["joint"]
                for k, s in zip(labels, (a, b, c), strict=True)
            ):
                raise ValueError("Outcomes do not partition the scores")
            for g in grade.stats.SUPPORT:
                if g != "all" and not row[g]:
                    continue
                complete = a["complete"]
                if complete != z["raw"]["complete"]:
                    raise ValueError("Lost starting assignment")
                counts[(g, arm, *labels)] += 1
                totals[g, arm, complete, "n"] += 1
                for k in ("t2", "verified", "joint"):
                    totals[g, arm, complete, k + "_gain"] += int(c[k] > a[k])
                    totals[g, arm, complete, k + "_loss"] += int(c[k] < a[k])
    return counts, totals


def run(root, receipt, counts):
    paths, t = inspect(root, receipt)
    out = csv.writer(sys.stdout, lineterminator="\n")
    if counts:
        fields = [
            "n",
            "t2_gain",
            "t2_loss",
            "verified_gain",
            "verified_loss",
            "joint_gain",
            "joint_loss",
        ]
        out.writerow(["group", "layout", "complete", *fields])
        for g, n in grade.stats.SUPPORT.items():
            for a in grade.stats.LAYOUTS:
                if sum(t[g, a, c, "n"] for c in (0, 1)) != n:
                    raise ValueError("Wrong subset")
                for c in (0, 1):
                    out.writerow([g, a, c, *[t[g, a, c, k] for k in fields]])
    else:
        out.writerow(["group", "layout", "lookup", "attached", "executed", "n"])
        for k, v in sorted(paths.items()):
            out.writerow([*k, v])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    p.add_argument("--counts", action="store_true")
    run(**vars(p.parse_args()))
