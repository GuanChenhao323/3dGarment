"""Pool front and back lengths per sleeve before comparing cap and other boundary strain."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(rows):
    sleeves = defaultdict(dict)
    for row in rows:
        side, panel, half = row["panel"].split("_")
        key = (int(row["rank"]), side)
        if (
            side not in ("left", "right")
            or panel != "sleeve"
            or half not in ("f", "b")
            or half in sleeves[key]
        ):
            raise ValueError("Unexpected sleeve panel")
        sleeves[key][half] = row
    roles = defaultdict(list)
    if set(sleeves) != {(n, s) for n in range(1, 19) for s in ("left", "right")}:
        raise ValueError("Incomplete paired design roster")
    for (n, side), faces in sleeves.items():
        if set(faces) != {"f", "b"} or faces["f"]["gathered"] != faces["b"]["gathered"]:
            raise ValueError("Incomplete material pair")
        ratios = {}
        for k in ("cap", "other"):
            lengths = [
                sum(float(r[f"{state}_{k}_mm"]) for r in faces.values())
                for state in ("drape", "cut")
            ]
            if min(lengths) <= 0:
                raise ValueError("Invalid length")
            ratios[k] = lengths[0] / lengths[1]
        roles[faces["f"]["gathered"]].append((n, ratios))
    for role, group in sorted(roles.items()):
        yield dict(
            gathered=role,
            sleeves=len(group),
            designs=len({n for n, _ in group}),
            median_cap_ratio=median(x["cap"] for _, x in group),
            median_other_ratio=median(x["other"] for _, x in group),
            cap_shorter_than_other=sum(x["cap"] < x["other"] for _, x in group),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurements", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.measurements.open(newline="") as f:
        rows = list(summarize(csv.DictReader(f)))
    with a.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
