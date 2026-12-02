"""Score the nine registered garments, pairing both candidate repeats to each target."""

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean


def summarize(rows):
    ranks = [12, 16, 32, 41, 93, 101, 112, 122, 126]
    if {int(row["rank"]) for row in rows} != set(ranks):
        raise ValueError("Incomplete replication roster")
    refs = ("repeat", "repeat2")
    base = ("interval", "interval_repeat")
    mirror = ("interval_mirror", "interval_mirror_repeat")
    for rank in ranks:
        subset = [r for r in rows if int(r["rank"]) == rank]
        runs = defaultdict(list)
        for row in subset:
            runs[row["arm"]].append(row)
        if set(runs) != set(refs + base + mirror):
            raise ValueError("Missing simulation or failure record")
        failed = {arm for arm, arm_rows in runs.items() if any(r["failure"] for r in arm_rows)}
        statuses = {}
        for arm in runs.keys() - failed:
            statuses[arm], = {(r["static"], int(r["body_contacts"]), int(r["self_contacts"]))
                              for r in runs[arm]}
        common = dict(rank=rank, failed=" ".join(sorted(failed)), successful_runs=len(statuses),
                      static_runs=sum(s[0] == "True" for s in statuses.values()),
                      clean_static_runs=sum(s == ("True", 0, 0) for s in statuses.values()))
        for metric in ("upper_curve_mm", "surface_mm"):
            if failed:
                yield dict(common, metric=metric)
                continue
            values = {}
            for arm, ref in product(base + mirror, refs):
                selected = [r for r in runs[arm] if r["reference"] == ref and r["seam"] == "upper"]
                if len(selected) != 4 or {(r["side"], r["half"]) for r in selected} != set(product(("left","right"),("f","b"))):
                    raise ValueError("Incomplete upper sleeve")
                values[arm, ref] = mean(float(r["curve_mm" if metric == "upper_curve_mm" else metric]) for r in selected)
            differences = [values[m, ref] - values[b, ref] for ref, m, b in product(refs, mirror, base)]
            yield dict(common, metric=metric, baseline_mm=mean(values[b,r] for b,r in product(base,refs)),
                       mirror_mm=mean(values[m,r] for m,r in product(mirror,refs)), delta_mm=mean(differences),
                       min_delta_mm=min(differences), max_delta_mm=max(differences))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.rows.open() as f:
        scores = list(summarize(list(csv.DictReader(f))))
    with a.out.open("x", newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in scores for k in r)))
        writer.writeheader()
        writer.writerows(scores)
