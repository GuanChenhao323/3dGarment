"""Summarize the four handoffs and three requests with one vote per registered garment."""

import argparse
import csv
from itertools import product
from pathlib import Path

H = ("plain", "gather")
EDITS = ("plus10", "half_excess", "double_excess")


def table(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    data = {}
    for r in rows:
        k = (int(r["rank"]), r["history"], r["receipt"], r["method"], r["request"])
        if k in data or int(r["joint"]) != int(r["repair"]) * int(r["edit"]):
            raise ValueError("Duplicate or inconsistent handoff")
        data[k] = r
    ranks = sorted({k[0] for k in data})
    methods = sorted({k[3] for k in data})
    if (
        not ranks
        or ranks != list(range(1, max(ranks) + 1))
        or set(data) != set(product(ranks, H, H, methods, EDITS))
    ):
        raise ValueError("Incomplete roster")
    return data, ranks, methods


def summarize(path, replay=None):
    data, ranks, methods = table(path)
    if replay:
        original, old, old_methods = table(replay)
        if ranks != old or not {"paper", "message"} <= set(methods) & set(old_methods):
            raise ValueError("Invalid replay roster")
        for k, r in data.items():
            n, h, v, m, e = k
            if m in old_methods and r != original[k]:
                raise ValueError("Overlapping conditions must replay exactly")
            if r["bits"] != original[n, h, v, "paper", e]["bits"]:
                raise ValueError("Unequal rate")

    def passed(n, m, editset):
        return all(
            int(data[n, h, v, m, e]["joint"]) for h, v, e in product(H, H, editset)
        )

    reference = {n for n in ranks if passed(n, "paper", EDITS)}
    for m in methods:
        complete = {n for n in ranks if passed(n, m, EDITS)}
        first = [data[n, h, v, m, "plus10"] for n, h, v in product(ranks, H, H)]
        for n, h, v in product(ranks, H, H):
            outcomes = [data[n, h, v, m, e] for e in EDITS]
            if any(
                len({r[k] for r in outcomes}) != 1
                for k in ("repair", "kept", "bits", "supported")
            ):
                raise ValueError("First stage changed across later requests")
        yield dict(
            method=m,
            designs=len(ranks),
            all_requests=len(complete),
            gained_vs_paper=len(complete - reference),
            lost_vs_paper=len(reference - complete),
            **{e: sum(passed(n, m, [e]) for n in ranks) for e in EDITS},
            supported=sum(int(r["supported"]) for r in first),
            handoffs=len(first),
            repair=sum(int(r["repair"]) for r in first),
            intact_kept=sum(
                int(r["kept"]) for r in first if r["history"] == r["receipt"]
            ),
            intact_count=len(ranks) * 2,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--replay",
        type=Path,
        help="Original same-roster file, for a matched-rate comparison",
    )
    a = p.parse_args()
    rows = list(summarize(a.scores, a.replay))
    with a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
