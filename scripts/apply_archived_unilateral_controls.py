"""Apply the pre-damage geometric controls to the exact same released action bank."""

import argparse
import csv
from pathlib import Path

from summarize_published_unilateral_damage import read


def run(a):
    bank = {(int(r["rank"]), r["damage"], r["mask"]): r for r in read(a.bank)}
    ranks = {n for n, _, _ in bank}
    selected = {}
    for path in (a.geometry, a.ranked):
        for r in read(path):
            n = int(r["rank"])
            if r["arm"] != "clean" or n not in ranks:
                continue
            key = (n, r["method"])
            if key in selected:
                raise ValueError("Duplicate source score")
            selected[key] = r
    methods = {m for _, m in selected}
    if any((n, m) not in selected for n in ranks for m in methods):
        raise ValueError("Incomplete source controls")
    rows = []
    for (n, m), r in sorted(selected.items()):
        for side in ("left", "right"):
            choice = r["selected"]
            truth = bank[n, side, "00"]["source"]
            if r["source"] != truth:
                raise ValueError("Different original garment")
            act = bank.get((n, side, choice), {})
            rows.append(
                {
                    "rank": n,
                    "damaged_side": side,
                    "source": truth,
                    "method": "archived_" + m,
                    "selected": choice,
                    "correct": int(choice == truth),
                    "joint": int(act.get("joint", 0)),
                }
            )
    with a.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bank", "geometry", "ranked", "output"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
