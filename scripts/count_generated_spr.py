"""Separate intrinsic checker acceptance from matched T2 and matched SPR."""

import argparse
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

from predict_stitch_program import digest, read

from sewable.eval.sewability import spr_from_report, t2_from_report


def indicators(r, entry, v):
    z = Counter(
        n=1,
        checked=0,
        no_match=0,
        checker_t2=0,
        unmatched_t2=0,
        paired_t2=0,
        checker_spr=0,
        unmatched_spr=0,
        paired_spr=0,
        partial_spr=0,
        complete_spr=0,
        verified=0,
    )
    if r["status"] not in ("ok", "no_match"):
        if r["t2"] or v["verified"] or "report" in entry:
            raise ValueError("Accepted a failure")
        return z
    report = entry["report"]
    intrinsic = int(t2_from_report(report))
    spr = int(spr_from_report(report))
    missed = int(r["matched"] == 0)
    if (
        missed != (r["status"] == "no_match")
        or r["t2"] > intrinsic
        or spr != intrinsic * (1 - r["t1_fail"])
    ):
        raise ValueError("Different checker or missing correspondence")
    paired = r["t2"] * spr
    z.update(
        checked=1,
        no_match=missed,
        checker_t2=intrinsic,
        unmatched_t2=missed * intrinsic,
        paired_t2=r["t2"],
        checker_spr=spr,
        unmatched_spr=missed * spr,
        paired_spr=paired,
        partial_spr=paired * (1 - r["complete"]),
        complete_spr=paired * r["complete"],
        verified=v["verified"],
    )
    if z["verified"] > z["complete_spr"] or z["paired_spr"] + z["unmatched_spr"] > spr:
        raise ValueError("Bad nesting")
    return z


def report(out, n):
    src = "all" if n == 500 else "first"
    manifest = read(out / (src + ".json"))
    stamp = digest(out / "protocol.json")
    if stamp != manifest["protocol"]:
        raise ValueError("Wrong study")
    groups = defaultdict(Counter)
    for i in range(1, n + 1):
        f = out / f"case_{i:03d}.json"
        if digest(f) != manifest["files"][f.name]:
            raise ValueError("Changed grade")
        rec = read(f)
        if rec["rank"] != i or rec["protocol"] != stamp:
            raise ValueError("Unpaired records")
        for arm, data in rec["arms"].items():
            for r in data["rows"]:
                name = r["method"]
                if arm == "continued" and name != "predicted":
                    continue
                z = indicators(
                    r, data["trace"]["arms"].get(name, {}), data["scores"][name]
                )
                for tag in ("all", "unseen") if rec["unseen"] else ("all",):
                    groups[tag, arm + "_" + name].update(z)
    summary = out / src / "scores.csv"
    if digest(summary) != manifest["files"][src + "/scores.csv"]:
        raise ValueError("Different summary")
    with summary.open(newline="") as f:
        baseline = {(r["support"], r["method"]): r for r in csv.DictReader(f)}
    if baseline.keys() != groups.keys():
        raise ValueError("Missing comparison")
    for key, z in groups.items():
        row = baseline[key]
        if any(
            int(row[k]) != z[q]
            for k, q in (
                ("n", "n"),
                ("verified", "verified"),
                ("t2", "paired_t2"),
                ("no_match", "no_match"),
            )
        ):
            raise ValueError("Different denominators")
        yield {"support": key[0], "method": key[1], **z}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, choices=[8, 500], default=8)
    data = list(report(**vars(ap.parse_args())))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(data[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
