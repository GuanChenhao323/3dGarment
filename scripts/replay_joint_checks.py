"""Intersect T2 with cut checks and post-solve correspondence on target replays."""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from predict_stitch_program import digest, read


def joint(replay, ease):
    if read(ease / "protocol.json")["source"] != digest(replay / "protocol.json"):
        raise ValueError("Different replay")
    groups = defaultdict(Counter)
    for i in range(1, 501):
        a = read(replay / f"target_{i:04d}.json")
        b = read(ease / f"ease_{i:04d}.json")
        r = {x["method"]: x for x in a["scores"]}
        if (
            a["rank"] != i
            or b["rank"] != i
            or a["design"] != b["design"]
            or len(r) != 4
            or not all(x["complete"] for x in r.values())
        ):
            raise ValueError("Expected paired complete exact targets")
        x = b["stats"]
        if (
            x["t2"] != r["predicted"]["t2"]
            or x["f1"] != r["predicted"]["f1"]
            or x["t1"] != r["predicted"]["t1_fail"]
        ):
            raise ValueError("Different input score")
        r["extra"] = dict(
            r["predicted"], t2=x["t2_after"], t1_fail=x["t1_after"], f1=x["f1_after"]
        )
        for m, row in r.items():
            t = bool(row["t2"])
            cut = not row["t1_fail"]
            same = abs(row["f1"] - 1) < 1e-12
            groups[m].update(
                n=1,
                t2=int(t),
                t1_fail=int(not cut),
                new_cut=int(not cut and not r["raw"]["t1_fail"]),
                cleared_cut=int(cut and r["raw"]["t1_fail"]),
                perfect_f1=int(same),
                t2_cut=int(t and cut),
                t2_cut_f1=int(t and cut and same),
            )
    return [{"method": m, **dict(x)} for m, x in groups.items()]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("replay", type=Path)
    ap.add_argument("ease", type=Path)
    table = joint(**vars(ap.parse_args()))
    w = csv.DictWriter(sys.stdout, fieldnames=list(table[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(table)
