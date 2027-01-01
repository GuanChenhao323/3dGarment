"""Cross the two drawing and execution programs on the same development image."""

import argparse
from collections import Counter
from pathlib import Path

from check_plan_evidence import render

from experiments.structure import verify_draft_feedback as verify

REPORT = Path("reports/draft_feedback_crossing.csv")
ARMS = ("hh", "ha", "ah", "aa")


def summarize(rows):
    counts = Counter()
    for row in rows:
        for reader, t in row["trials"].items():
            for stage in ("raw", "final"):
                z = [t["scores"][a][stage] for a in ARMS]
                for metric in (
                    "self_pass",
                    "joint",
                    "verified",
                    "full_rule",
                    "t2",
                    "t1_fail",
                ):
                    path = "p" + "".join(str(int(x[metric])) for x in z)
                    counts[reader, stage, metric, path] += 1
    return [
        dict(zip(("reader", "stage", "metric", "path", "n"), (*k, n), strict=True))
        for k, n in sorted(counts.items())
    ]


def main(root, full, published):
    path = root / verify.study.STUDY
    store = verify.study.store.old
    store.private(root)
    index = store.bind(path, verify.GRADE)
    rows = [store.checked(path, index, i) for i in range(1, 501 if full else 9)]
    data = render(summarize(rows))
    if published and full and data != REPORT.read_bytes():
        raise ValueError("Changed paths")
    print(data.decode("ascii"), end="")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    main(**vars(p.parse_args()))
