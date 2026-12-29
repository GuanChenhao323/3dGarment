"""Independent reciprocal checks on the sealed exchange, without reading target files."""

import argparse
import csv
from collections import Counter
from fractions import Fraction
from pathlib import Path

from predict_stitch_program import digest, read

from experiments.structure import grade_layout_exchange as grade

INTRINSIC = (
    "valid",
    "generation_rejected",
    "solver_failed",
    "relation_rejected",
    "self_pass",
    "t1_fail",
)


def verify(rows):
    counts = Counter()
    index = {}
    for i, r in rows.items():
        ids = r["peers"]
        if ids != sorted(set(ids)) or i not in ids or r["repeated"] != (len(ids) > 1):
            raise ValueError("Invalid group")
        others = [j for j in ids if i != j] or [i]
        for j, path in zip(others, r["paths"], strict=True):
            if rows[j]["peers"] != ids or len(path) != 4 or path[0] != r["paths"][0][0]:
                raise ValueError("Unpaired exchange")
            if (i == j and not all(v == path[0] for v in path)) or (
                not r["varying"] and path[:2] != path[2:]
            ):
                raise ValueError("Changed null")
            if any(
                v["joint"] != v["verified"] * v["full_rule"] * v["self_pass"]
                for v in path
            ):
                raise ValueError("Joint check")
            if (
                path[0]["complete"] != path[2]["complete"]
                or path[1]["complete"] != path[3]["complete"]
            ):
                raise ValueError("Assignment depended on command")
            index[i, j] = path
            if i == j:
                continue
            counts["pairs"] += 1
            for arm, s in enumerate(path):
                for k in grade.stats.METRICS:
                    counts[arm, k] += Fraction(s[k], len(others))
    for (i, j), path in index.items():
        reverse = index[j, i]
        for a, v in enumerate(path):
            if any(v[k] != reverse[3 - a][k] for k in INTRINSIC):
                raise ValueError("Drawing changed between recipients")
    return counts


def audit(root, receipt):
    folder = root / grade.STUDY
    cfg = read(folder / "protocol.json")
    if cfg["code"] != digest(Path(grade.__file__)) or cfg["stats"] != digest(
        Path(grade.stats.__file__)
    ):
        raise ValueError("Unexpected release")
    files = grade.store.old.bind(folder, receipt)
    rows = {i: grade.store.old.checked(folder, files, i) for i in range(1, 501)}
    counts = verify(rows)
    tables = grade.stats.tables(list(rows.values()))
    if counts["pairs"] != 1034:
        raise ValueError("Lost exchange")
    for r in tables["layout_exchange.csv"]:
        if r["group"] != "repeated":
            continue
        a = grade.stats.ARMS.index(r["policy"])
        for k in grade.stats.METRICS:
            scale = 1000000 if k in grade.stats.BINARY else 1
            if abs(counts[a, k] * scale / 214 - r[k]) > Fraction(1, 2):
                raise ValueError("Mean drift")
    for name, table in tables.items():
        with (folder / "all" / name).open(encoding="ascii") as f:
            if list(csv.DictReader(f)) != [
                {k: str(v) for k, v in row.items()} for row in table
            ]:
                raise ValueError("Changed table")
    print(
        "Reciprocal paths, intrinsic checks, target weighting and tables verified",
        counts["pairs"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    audit(**vars(p.parse_args()))
