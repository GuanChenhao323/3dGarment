"""Audit native stitch coverage on frozen validation and find shifted historical 3D target labels."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("records", "dataset", "bounded", "edited", "discordant", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    cases = {}
    expanded = {}
    tags = Counter()
    with a.records.open() as f:
        for r in map(json.loads, islice(f, 500)):
            gid = r["id"].split(":")[0]
            batch, body, sid = gid.split("__")
            native = json.loads(
                (
                    a.dataset / batch / body / sid / (sid + "_specification.json")
                ).read_text()
            )["pattern"]["stitches"]
            indices = [i for i, st in enumerate(native) if len(st) == 2]
            extra = [(i, st[2:]) for i, st in enumerate(native) if len(st) != 2]
            tags.update(json.dumps(s) for _, s in extra)
            if gid in cases:
                raise ValueError("Duplicated garment ID")
            cases[gid] = {
                "native": len(native),
                "two_side_rows": len(indices),
                "other": extra,
                "frozen_visible": len(json.loads(r["geometry_text"])["stitches"]),
            }
            expanded[gid] = indices
    if len(cases) != 500:
        raise ValueError("Incomplete frozen validation")
    rosters = {}
    data = json.loads((a.bounded / "metrics.json").read_text())["cases"]
    rosters["bounded"] = [
        (r["id"], s["native_stitch"]) for r in data for s in r["seams"]
    ]
    ids = (a.edited / "ids.txt").read_text().splitlines()
    rosters["edited"] = [
        (
            g,
            json.loads(
                (
                    a.edited / g.split("__")[-1] / "reference_0" / "export.json"
                ).read_text()
            )["stitch"],
        )
        for g in ids
    ]
    disc = json.loads((a.discordant / "target_metrics.json").read_text())
    if isinstance(disc, dict):
        disc = disc["cases"]
    rosters["discordant"] = [(r["id"], r["stitch"]) for r in disc]
    summaries = {}
    for label, pairs in rosters.items():
        summaries[label] = {
            "targets": len(pairs),
            "shifted": [
                {"id": g, "old": i, "native": expanded[g][i]}
                for g, i in pairs
                if expanded[g][i] != i
            ],
        }
    out = {
        "n": len(cases),
        "native": sum(r["native"] for r in cases.values()),
        "two_side_rows": sum(r["two_side_rows"] for r in cases.values()),
        "frozen_visible": sum(r["frozen_visible"] for r in cases.values()),
        "with_extra": sum(bool(r["other"]) for r in cases.values()),
        "extra_tags": tags,
        "rosters": summaries,
        "cases": cases,
    }
    with a.out.open("x") as target:
        json.dump(out, target, indent=2)


if __name__ == "__main__":
    main()
