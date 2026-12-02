"""Compare predetermined and conditional tape positions against archived candidate CAD scores."""

import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from sleeve_query_geometry import rounded, score_sites

RATIOS = (1.05, 1.075, 1.10, 1.125, 1.15)
SITES = tuple(i / 8 for i in range(1, 8))


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def number(s):
    return float(s) if s else None


def policies(sample, model):
    bysite = {float(r["site"]): r for r in sample}
    if len(sample) != 7 or tuple(sorted(bysite)) != SITES:
        raise ValueError("Incomplete stations")
    refs = {
        i: {s: number(row[f"{model}_{i}"]) for s, row in bysite.items()}
        for i in range(5)
    }
    usable = tuple(s for s in SITES if all(refs[i][s] is not None for i in refs))
    pairs = [tuple(map(int, p.split("-"))) for p in sample[0]["pairs"].split("|")]

    def best(options, critical):
        return max(options, default=(), key=lambda z: score_sites(z, refs, critical))

    primary = best(combinations(usable, 1), pairs)

    def match(sites):
        return [
            i
            for i in refs
            if sites
            and all(
                s in usable
                and bysite[s]["measured_mm"]
                and rounded(float(bysite[s]["measured_mm"]), 5)
                == rounded(refs[i][s], 5)
                for s in sites
            )
        ]

    remaining = match(primary)
    sequential = primary
    if len(remaining) > 1:
        critical = [(i, j) for i, j in pairs if i in remaining and j in remaining]
        second = best(
            ((s,) for s in usable if s not in primary),
            critical or list(combinations(remaining, 2)),
        )
        sequential += second
    options = dict(
        fixed1=(0.25,),
        fixed2=(0.25, 0.5),
        chosen1=primary,
        chosen2=best(combinations(usable, 2), pairs),
        proximal=(0.125,),
        sequential=sequential,
    )
    for name, sites in options.items():
        allowed = match(sites)
        i = allowed[0] if len(allowed) == 1 else None
        passed = int(
            i is not None
            and int(sample[0][f"repair_{i}"])
            and int(sample[0][f"edit_{i}"])
        )
        yield dict(
            policy=name,
            sites="|".join(map(str, sites)),
            compatible_count=len(allowed),
            choice=RATIOS[i] if i is not None else None,
            joint=passed,
            tapes=len(sites),
        )


def evaluate(bank, flat, draped):
    groups = defaultdict(list)
    for r in rows(bank):
        groups[r["rank"], r["truth"], r["repeat"]].append(r)
    if len(groups) != 24:
        raise ValueError("Expected four garments, three targets and two starts")
    for model, path in (("flat", flat), ("draped", draped)):
        controls = {
            (r["rank"], r["truth"], r["repeat"], r["policy"]): r
            for r in rows(path)
            if r["surface"] == "draped"
        }
        if len(controls) != 96:
            raise ValueError("Expected four archived policies per observed target")
        for key, sample in groups.items():
            for out in policies(sample, model):
                if out["policy"] not in ("proximal", "sequential"):
                    old = controls[(*key, out["policy"])]
                    if (
                        old["sites"],
                        int(old["compatible_count"]),
                        number(old["choice"]),
                        int(old["joint"]),
                    ) != (
                        out["sites"],
                        out["compatible_count"],
                        out["choice"],
                        out["joint"],
                    ):
                        raise ValueError(f"Control mismatch: {model} {key} {out}")
                yield dict(
                    cohort=sample[0]["cohort"],
                    rank=key[0],
                    truth=key[1],
                    repeat=key[2],
                    model=model,
                    **out,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("bank", "flat", "draped", "output"):
        p.add_argument(field, type=Path)
    a = p.parse_args()
    result = list(evaluate(a.bank, a.flat, a.draped))
    with a.output.open("x", newline="") as f:
        w = csv.DictWriter(f, result[0])
        w.writeheader()
        w.writerows(result)
