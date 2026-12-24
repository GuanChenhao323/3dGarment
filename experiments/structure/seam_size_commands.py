"""Cross the frozen gather programs with the Pair head's geometric outcomes."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

ARCHIVE = "ca442cfb68a85f525009b2a2e60f608985fe776828dcfd16e6aee3d56b81c315"


def split(rows):
    for group in ("all", "separated", "unseen", "novel"):
        valid = [r for r in rows if group == "all" or r[group]]
        for subset in ("eligible", "placed_cut", "improved_placed_cut"):
            stats = {
                k: 0
                for k in (
                    "n",
                    "length_fail",
                    "wrong_site",
                    "wrong_donor",
                    "wrong_amount",
                    "correct_but_failed",
                    "incorrect_but_passed",
                    "correct_and_passed",
                )
            }
            for r in valid:
                if not r["eligible"]:
                    continue
                z, b = r["scores"]["pair"], r["scores"]["original"]
                if subset != "eligible" and not (z["located"] and z["cut_ok"]):
                    continue
                if subset == "improved_placed_cut" and not all(
                    z[f] < b[f] for f in ("goal", "drawn", "rms")
                ):
                    continue
                sites, sides, amounts = r["program"]
                if not 0 <= amounts <= sides <= sites <= 1:
                    raise ValueError("Program hierarchy")
                stats["n"] += 1
                if z["length_ok"]:
                    stats[
                        "correct_and_passed" if amounts else "incorrect_but_passed"
                    ] += 1
                else:
                    stats["length_fail"] += 1
                    reason = next(
                        (
                            key
                            for key, v in zip(
                                ("wrong_site", "wrong_donor", "wrong_amount"),
                                r["program"],
                                strict=True,
                            )
                            if not v
                        ),
                        "correct_but_failed",
                    )
                    stats[reason] += 1
            yield {"group": group, "subset": subset, **stats}


def checked(path, sha):
    b = path.read_bytes()
    if hashlib.sha256(b).hexdigest() != sha:
        raise ValueError("Changed source")
    return json.loads(b)


def run(root):
    p = root / "grade_seam_size"
    done = checked(p / "all/done.json", ARCHIVE)
    rows = []
    for i in range(1, 501):
        name = f"case_{i:03d}.json"
        r = checked(p / name, done["files"][name])
        sep = checked(root / "gather_separation" / name, r["input"][3])
        if not (
            i == r["rank"] == sep["rank"]
            and r["eligible"] == sep["order"]
            and r["separated"] == int(sep["group"] == "separated")
        ):
            raise ValueError("Different case")
        rows.append({**r, "program": [sep[k] for k in ("sites", "sides", "amounts")]})
    table = list(split(rows))
    out = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    out.writeheader()
    out.writerows(table)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(**vars(p.parse_args()))
