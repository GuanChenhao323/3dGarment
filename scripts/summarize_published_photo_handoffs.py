"""Compare paired downstream decisions, verify shared controls and bootstrap by rank."""

import argparse
import csv
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def by_case(records):
    result = {
        (int(r["rank"]), r["history"], r["condition"], r["method"]): r for r in records
    }
    if len(result) != len(records):
        raise ValueError("Repeated method and handoff")
    return result


def save(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run(a):
    table = by_case(read(a.scores))
    cases = [
        (n, h, c)
        for n in range(1, 42)
        for h in ("plain", "gather")
        for c in ("intact", "substituted")
    ]
    methods = (
        "photo",
        "permuted_photo",
        "bit_received_ratio",
        "bit_midrange",
        "received_ruler",
        "archived_class",
    )
    if set(table) != {(*case, m) for case in cases for m in methods}:
        raise ValueError("Incomplete 164-way comparison")
    flags = {}
    for r in read(a.readout):
        if r["representation"] == "vision_spatial":
            flags[int(r["rank"]), r["history"], int(r["shuffled"])] = int(r["selected"])
    for n, h, c in cases:
        for m, perm in (("photo", 0), ("permuted_photo", 1)):
            if flags[n, h, perm] != int(table[n, h, c, m]["selected"]):
                raise ValueError("Photo decision changed across stages")
    for file, controls in (
        (a.strict, ("received_ruler", "archived_class")),
        (a.ease, ("bit_received_ratio", "bit_midrange")),
    ):
        prefix = by_case(read(file))
        for n, h, c in cases:
            if n <= 8:
                for m in controls:
                    if any(
                        table[n, h, c, m][k] != prefix[n, h, c, m][k]
                        for k in (
                            "selected",
                            "supported",
                            "input_pass",
                            "input_status",
                            "repair",
                            "edit",
                            "joint",
                            "kept",
                        )
                    ):
                        raise ValueError(
                            "Control differs from the independent frozen-model scoring"
                        )
    indices = np.random.default_rng(173).integers(0, 41, size=(10000, 41))
    summary = []
    for m in methods:
        for h in ("all", "plain", "gather"):
            for cond in ("all", "intact", "substituted"):
                xs = [
                    case
                    for case in cases
                    if h in ("all", case[1]) and cond in ("all", case[2])
                ]
                rows = [table[(*k, m)] for k in xs]
                base = [table[(*k, "received_ruler")] for k in xs]
                curr = np.array([int(r["joint"]) for r in rows])
                delta = curr - np.array([int(r["joint"]) for r in base])
                paired = delta.reshape(41, -1).mean(axis=1)
                lo, hi = np.quantile(paired[indices].mean(axis=1), [0.025, 0.975])
                summary.append(
                    {
                        "method": m,
                        "history": h,
                        "condition": cond,
                        "n": len(rows),
                        "class_correct": sum(int(r["correct"]) for r in rows),
                        "supports": sum(int(r["supported"]) for r in rows),
                        "source_pass": sum(int(r["input_pass"]) for r in rows),
                        "repair": sum(int(r["repair"]) for r in rows),
                        "repair_rescues": sum(
                            r["input_pass"] == "0" and r["repair"] == "1" for r in rows
                        ),
                        "repair_losses": sum(
                            r["input_pass"] == "1" and r["repair"] == "0" for r in rows
                        ),
                        "edit": sum(int(r["edit"]) for r in rows),
                        "joint": int(curr.sum()),
                        "joint_gains": int(sum(delta > 0)),
                        "joint_losses": int(sum(delta < 0)),
                        "joint_rate_diff": float(delta.mean()),
                        "rank_boot_lo": float(lo),
                        "rank_boot_hi": float(hi),
                    }
                )
    save(a.out, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("scores", "readout", "strict", "ease", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
