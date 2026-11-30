"""Pair actual second-stage seam addresses and isolate the two development cuts."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair


def summarize(run, out):
    if not (run / "aggregate.csv").is_file():
        raise ValueError("Unfinished allocation study")
    with (run / "aggregate.csv").open(newline="") as f:
        summary = list(csv.DictReader(f))
    cohort = summary[0]["cohort"]
    records = [json.loads(line) for line in (run / "cases.jsonl").read_text().splitlines()]
    if len(records) != int(summary[0]["garments"]) or len(
        {r["id"] for r in records}
    ) != len(records):
        raise ValueError("Incomplete or duplicated roster")
    groups = {cohort: records}
    if cohort == "replication":
        groups["development"] = [records[i] for i in (0, 4)]
        groups["other126"] = [r for i, r in enumerate(records) if i not in (0, 4)]
    with out.open("x", newline="") as f:
        writer = None
        for group, rs in groups.items():
            for arm, other in [
                ("v2", "equal"),
                ("fixed_model", "v2"),
                ("adaptive_model", "fixed_model"),
                ("fixed_model", "fixed_geometry"),
                ("fixed_model", "all_model"),
                ("fixed_model", "equal"),
                ("declared", "fixed_model"),
            ]:
                totals = Counter()
                per = []
                for r in rs:
                    x, y = [r["arms"][k] for k in (arm, other)]
                    a, b = [r["stage_two_changes"][k] for k in (arm, other)]
                    gain, loss = [
                        {pair(*key) for key in a[k]} for k in ("restored", "harmed")
                    ]
                    cg, cl = [
                        {pair(*key) for key in b[k]} for k in ("restored", "harmed")
                    ]
                    totals.update(
                        {
                            "arm_only_restored": len(gain - cg),
                            "other_only_restored": len(cg - gain),
                            "arm_only_harmed": len(loss - cl),
                            "other_only_harmed": len(cl - loss),
                            "arm_bits": x["coordinate_bits"]
                            + x["rectangle_bits"]
                            + x["ratio_bits"],
                            "other_bits": y["coordinate_bits"]
                            + y["rectangle_bits"]
                            + y["ratio_bits"],
                        }
                    )
                    per.append(len(gain) - len(cg))
                v = np.array(per)
                draws = np.random.default_rng(20261201).integers(
                    len(rs), size=(2000, len(rs))
                )
                lo, hi = np.percentile(v[draws].sum(axis=1), [2.5, 97.5])
                row = dict(
                    group=group,
                    designs=len(rs),
                    arm=arm,
                    comparator=other,
                    **totals,
                    net_restored=v.sum(),
                    lo95=lo,
                    hi95=hi,
                )
                if writer is None:
                    writer = csv.DictWriter(f, list(row))
                    writer.writeheader()
                writer.writerow(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("study", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    summarize(a.study, a.out)
