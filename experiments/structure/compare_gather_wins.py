"""Compare construction with regrading at the 23 original gains over Equal."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

PARENTS = {
    "closure_lookup_location": "d91401ac510df6beef279e0ef39afce08108c7469c19dcf8f88f5575e7b8d4f8",
    "gather_separation": "0e9a7c30129165ff8e3644728fefc0b6f9e2da79583f75ab4313dd15ec7d83ef",
}


def load(path, expected):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Invalid private archive")
    return json.loads(data)


def cases(root, name):
    folder = root / name
    idx = load(folder / "all/done.json", PARENTS[name])
    for i in range(1, 501):
        f = f"case_{i:03d}.json"
        row = load(folder / f, idx["files"][f])
        if row["rank"] != i or row["source"] != idx["source"]:
            raise ValueError("Invalid provenance")
        yield row


def hit(z, k):
    v = z["scores"].get(k, {}).get("after")
    return int(
        v is not None and not v["bad"] and not v["cut"] and v["rms"] <= 20.00000001
    )


def table(rows):
    wins = []
    for a, b in rows:
        if (
            a["input"][1] != b["input"][0]
            or hit(a, "predicted") != b["predicted"]
            or hit(a, "equal") != b["equal"]
        ):
            raise ValueError("Different original comparison")
        if b["delta"] == 1:
            wins.append(
                (
                    b["exclude_fixed"],
                    hit(a, "fixed"),
                    hit(a, "local"),
                    b["neutral"] == 1,
                )
            )
    if len(wins) != 23 or [sum(k) for k in zip(*wins, strict=True)] != [1, 22, 22, 19]:
        raise ValueError("Changed win cohort")
    for ex in (0, 1):
        for fixed in (0, 1):
            for local in (0, 1):
                cells = [w[3] for w in wins if w[:3] == (ex, fixed, local)]
                yield [ex, fixed, local, len(cells), sum(cells)]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    root = cli.parse_args().root
    rows = list(table(zip(*(cases(root, k) for k in PARENTS), strict=True)))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ["excludes_fixed", "fixed_pass", "local_pass", "wins", "also_neutral_win"]
    )
    writer.writerows(rows)
