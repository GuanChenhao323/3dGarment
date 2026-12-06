"""Compare the same published design and source packet across two released bodies."""

import argparse
import csv
from itertools import product
from math import isfinite
from pathlib import Path

BODIES = ("default_body", "random_body")
METHODS = ("endpoint", "center", "split", "menu", "queried", "exact")
STAGES = ("repair", "reduce", "increase")


def summarize(folder):
    groups = {}
    for cohort, count in (("fourth", 5), ("fifth", 5), ("sixth", 3)):
        path = folder / f"natural_reduction_body_{cohort}.csv"
        with path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        for r in rows:
            key = cohort, int(r["rank"]), r["case"], float(r["decrement"])
            group = groups.setdefault(key, {})
            slot = r["method"], r["body"]
            if slot in group:
                raise ValueError(f"Duplicate method/body for {key}")
            group[slot] = r
        if len(rows) != len(METHODS) * len(BODIES) * count:
            raise ValueError(f"Wrong number of rows for {cohort}")
    if len({k[:2] for k in groups}) != 5 or sorted(k[2] for k in groups) != (
        ["control"] * 9 + ["event"] * 2 + ["tie"] * 2
    ):
        raise ValueError("Expected the registered five designs and thirteen requests")
    for key, g in groups.items():
        if g.keys() != set(product(METHODS, BODIES)):
            raise ValueError(f"Incomplete pair for {key}")
        for m in METHODS:
            a, b = (g[m, body] for body in BODIES)
            for field in ("byte", "reply_bits", "truth", "survives"):
                if a[field] != b[field]:
                    raise ValueError(f"{field} changed between bodies for {key}")
            for row in (a, b):
                for stage in STAGES:
                    status, raw = row[stage + "_pass"], row[stage + "_mm"]
                    mm = float(raw) if raw else None
                    if (
                        status not in ("0", "1")
                        or (mm is not None and (not isfinite(mm) or mm < 0))
                        or (status == "1" and (mm is None or mm > 3))
                    ):
                        raise ValueError(f"Invalid grade for {key}")
    for ties in (False, True):
        selected = [g for k, g in groups.items() if (k[2] == "tie") == ties]
        for m in METHODS:
            outcomes = []
            for body in BODIES:
                rows = [g[m, body] for g in selected]
                outcomes.append(
                    [all(r[s + "_pass"] == "1" for s in STAGES) for r in rows]
                )
                print(
                    "tie" if ties else "registered",
                    m,
                    body,
                    "passes",
                    sum(outcomes[-1]),
                    "of",
                    len(rows),
                    "replies",
                    sum(int(r["reply_bits"]) for r in rows),
                    "max final mm",
                    max(
                        (float(r["increase_mm"]) for r in rows if r["increase_mm"]),
                        default=None,
                    ),
                )
            print(
                "changed pass outcome",
                sum(a != b for a, b in zip(*outcomes, strict=True)),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reports", type=Path)
    summarize(p.parse_args().reports)
