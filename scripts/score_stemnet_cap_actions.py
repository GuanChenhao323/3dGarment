"""Trace the published parameter head's two sleeve decisions through saved CAD executions."""

import argparse
from collections import Counter
from pathlib import Path

from test_stemnet_cap_drapes import digest, read, write_once


def run(args):
    summary = read(args.direct / "summary.json")
    roster = read(args.images / "summary.json")
    protocol = read(args.direct / "protocol.json")
    if protocol["images"] != digest(args.images / "summary.json") or summary["n"] != len(roster):
        raise ValueError("Different parameter-head and observation cohorts")
    methods = {}
    for mode, expected in summary["counts"].items():
        counts = Counter()
        for gid in roster:
            sid = gid.split("__")[-1]
            cad = read(args.projection / (sid + ".json"))
            if cad["id"] != gid:
                raise ValueError("Different CAD garment")
            complete = passed = True
            for repeat in range(2):
                pair = []
                for history in ("gather", "plain"):
                    key = history + str(repeat)
                    result = read(args.direct / (sid + "_" + key + ".json"))
                    if result["id"] != [gid, key]:
                        raise ValueError("Different target realization")
                    action = result["predictions"].get(mode, {}).get("action")
                    pair.append(action)
                    counts[f"{history}/{action}"] += 1
                    correct = action == int(history == "gather")
                    counts["correct"] += correct
                    complete &= correct
                passed &= None not in pair and bool(cad["original"]["".join(map(str, pair))]["joint"])
            counts["intent"] += complete
            counts["joint_cad"] += passed
        if (counts["correct"], counts["intent"]) != (expected["queries"], expected["garments"]):
            raise ValueError("Direct predictions failed to replay")
        methods[mode] = dict(counts)
    args.out.mkdir(parents=True, exist_ok=True)
    write_once(args.out / "summary.json", {"n": len(roster), "methods": methods,
               "direct": digest(args.direct / "protocol.json"),
               "projection": digest(args.projection / "protocol.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("direct", "images", "projection", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(parser.parse_args())
