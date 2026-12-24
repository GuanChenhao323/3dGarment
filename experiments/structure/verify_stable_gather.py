"""Reconstruct the stable-gather tables from the sealed, sparse JSON counts."""

import argparse
from collections import Counter
from pathlib import Path

from experiments.structure import stable_gather as study

RECEIPT = "68ec852e889ef80340e129908fd6a0a1181ef07561d77ed87385d3be3832be16"


def restore_counts(mapping):
    if set(mapping) != set(study.FAMILIES):
        raise ValueError("Missing reference family")
    for family, counts in mapping.items():
        if counts and (
            "targets" not in counts
            or counts["targets"] <= 0
            or not set(study.MEASURES) <= counts.keys()
        ):
            raise ValueError("Incomplete nonempty counts")
        mapping[family] = Counter(counts)


def check(root):
    old = study.old
    path = root / study.STUDY
    stamp = old.read(path / "protocol.json")
    if (
        old.digest(Path(study.__file__)) != stamp["code"]
        or old.digest(study.SPEC) != stamp["spec"]
    ):
        raise ValueError("Changed implementation")
    index = old.bind(path, RECEIPT)
    parents = [old.bind(root / k, h) for k, h in stamp["archives"].items()]
    old.base.check(path, "first")
    old.base.check(path, "all")
    first = old.read(path / "first/done.json")["files"]
    if first != {
        f"case_{i:03d}.json": index[f"case_{i:03d}.json"] for i in range(1, 9)
    }:
        raise ValueError("Changed pilot")
    records = []
    for i in range(1, 501):
        row = old.checked(path, index, i)
        if row["input"] != [v[f"case_{i:03d}.json"] for v in parents]:
            raise ValueError("Changed parents")
        for arm in study.src.ARMS:
            restore_counts(row["totals"][arm])
        records.append(row)
    tables = study.tables(records)
    if {"all/" + f for f in tables} != {f for f in index if f.endswith(".csv")}:
        raise ValueError("Incomplete table set")
    for name, t in tables.items():
        if (
            not old.render(t)
            == (path / "all" / name).read_bytes()
            == (Path("reports") / name).read_bytes()
        ):
            raise ValueError("Table drift")
        print(name, len(t))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    check(**vars(cli.parse_args()))
