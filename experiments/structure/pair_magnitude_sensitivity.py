"""Audit the published S210 counts and charge all single-zero cases as failures."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ARMS = ("predicted", "direction", "magnitude", "both", "global", "project")
GROUPS = ("all", "separated", "unseen", "novel")
MEASURES = ("valid", "cut_ok", "length_ok", "located", "combined")


def read(path, expected):
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != expected:
        raise ValueError("Digest mismatch")
    return json.loads(b)


def load(folder, archive):
    idx = read(folder / "all/done.json", archive)
    rows = []
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        r = read(folder / name, idx["files"][name])
        if r["rank"] != i or r["source"] != idx["source"]:
            raise ValueError("Wrong row")
        rows.append(r)
    with (folder / "all/pair_magnitude_counts.csv").open(encoding="ascii") as f:
        raw = list(csv.DictReader(f))
    if len(raw) != 24:
        raise ValueError("Incomplete counts")
    for v in raw:
        group = v["group"]
        arm = v["arm"]
        seq = [r for r in rows if group == "all" or r[group]]
        if int(v["n"]) != len(seq) or int(v["eligible"]) != sum(
            r["eligible"] for r in seq
        ):
            raise ValueError("Membership drift")
        for k in MEASURES:
            if int(v[k]) != sum(r["scores"][arm][k] for r in seq):
                raise ValueError("Aggregate drift")
    if (
        sum(r["zero_sides"] for r in rows) != 5
        or sum(r["zero_sides"] > 0 for r in rows) != 3
    ):
        raise ValueError("Unexpected zero count")
    return rows


def sensitivity(rows):
    for g in GROUPS:
        seq = [r for r in rows if g == "all" or r[g]]
        good = [r for r in seq if not r["zero_sides"]]
        for k in ARMS:
            yield [
                g,
                k,
                len(seq),
                len(seq) - len(good),
                sum(r["zero_sides"] for r in seq),
                *(sum(r["scores"][k][metric] for r in good) for metric in MEASURES),
            ]


def compare_first(root):
    # Compare all saved fields except the code stamp and the new zero count.
    prior = root / "pair_magnitude"
    folder = root / "pair_magnitude_checked"
    original = read(
        prior / "first/done.json",
        "1e4435f60dfef645447d9d1999480abf928885443a686ac6925c7cb2e5f914c0",
    )
    current = json.loads((folder / "first/done.json").read_bytes())
    for i in range(1, 9):
        name = f"case_{i:03d}.json"
        a = read(prior / name, original["files"][name])
        b = read(folder / name, current["files"][name])
        if (
            b.pop("zero_sides") != 0
            or a.pop("source") != original["source"]
            or b.pop("source") != current["source"]
            or a != b
        ):
            raise ValueError("Pilot changed")
    print("Eight unchanged pilot records", file=sys.stderr)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("archive", nargs="?")
    args = cli.parse_args()
    compare_first(args.root)
    if args.archive:
        data = load(args.root / "pair_magnitude_checked", args.archive)
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(["group", "arm", "n", "charged", "zero_sides", *MEASURES])
        out.writerows(sensitivity(data))
