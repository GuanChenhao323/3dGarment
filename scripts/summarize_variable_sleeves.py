"""Summarize the matched variable-fullness commands using only published scalar results."""

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def cases(rows, method):
    result = {}
    for row in rows:
        if row["method"] == method:
            key = tuple(row[k] for k in ("rank", "half", "mask", "damage"))
            if key in result or row["joint"] not in ("0", "1"):
                raise ValueError(f"Duplicate or ungraded command in {method}")
            result[key] = row
    return result


def run(a):
    baseline = read(a.base)
    packet = cases(baseline, "packet")
    groups = ("clean", "insert", "delete", "shift")
    if Counter(k[3].split("_")[0] for k in packet) != {g: 32 for g in groups}:
        raise ValueError("Expected all four conditions with 32 commands each")
    methods = {
        m: cases(baseline, m)
        for m in ("mask_fixed", "mask_ratio", "packet", "exact_amount")
    }
    if a.prefix:
        revised = cases(read(a.prefix), "prefix")
        if revised.keys() != packet.keys():
            raise ValueError("Incomplete prefix results")
        for k, r in revised.items():
            for field in (
                "length",
                "estimated",
                "left",
                "right",
                "read_left",
                "read_right",
                "packet_bytes",
            ):
                if r[field] != packet[k][field]:
                    raise ValueError(f"Unmatched {field} at {k}")
        methods["prefix"] = revised
    if a.receipt:
        rows = read(a.receipt)
        for m in ("receipt_ruler", "exact_receipt"):
            methods[m] = cases(rows, m)
    print("method clean insert delete shift total gains_vs_packet losses_vs_packet")
    for m, res in methods.items():
        if res.keys() != packet.keys():
            raise ValueError(f"Unmatched commands in {m}")
        counts = Counter(
            k[3].split("_")[0] for k, r in res.items() if r["joint"] == "1"
        )
        print(
            m,
            *(counts[g] for g in groups),
            sum(counts.values()),
            sum(r["joint"] > packet[k]["joint"] for k, r in res.items()),
            sum(r["joint"] < packet[k]["joint"] for k, r in res.items()),
        )
    if a.bounds:
        if not a.receipt:
            raise ValueError("Receipt bounds require the measured-ruler command table")
        hist = defaultdict(list)
        for k, r in methods["receipt_ruler"].items():
            hist[(k[0], k[1], r["receipt_sha256"])].append(int(r["joint"]))
        bounds = read(a.bounds)
        if len(bounds) != len(hist):
            raise ValueError("Wrong number of receipt groups")
        upper = 0
        for r in bounds:
            actual = hist.pop((r["rank"], r["half"], r["receipt_sha256"]))
            bound = int(r["success_upper"])
            if len(actual) != int(r["commands"]) or not sum(actual) <= bound <= len(
                actual
            ):
                raise ValueError("Invalid per-receipt bound")
            upper += bound
        print("receipt_only_success_upper", upper)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    for name in ("--prefix", "--receipt", "--bounds"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
