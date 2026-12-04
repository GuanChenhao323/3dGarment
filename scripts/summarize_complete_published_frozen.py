"""Audit all paired frozen-model paper edits and both directions of intent error."""

import argparse
import csv
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def index(rows):
    d = {(int(r["rank"]), r["history"], r["condition"], r["method"]): r for r in rows}
    if len(d) != len(rows):
        raise ValueError("Repeated condition")
    return d


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main(a):
    full = index(read(a.scores) + read(a.ease))
    methods = sorted({k[-1] for k in full})
    expected = {
        (n, h, c, m)
        for n in range(1, 42)
        for h in ("plain", "gather")
        for c in ("intact", "substituted")
        for m in methods
    }
    if len(methods) != 7 or full.keys() != expected:
        raise ValueError("Expected all 164 matched decisions per method")
    prefix = index(read(a.prefix) + read(a.ease_prefix))
    if len(prefix) != 32 * 7:
        raise ValueError("Invalid frozen prefix")
    for k, r in prefix.items():
        if any(v != full[k].get(col) for col, v in r.items()):
            raise ValueError(f"Prefix mismatch at {k}")
    rows = []
    diff = []
    for label, ranks in (("all", range(1, 42)), ("confirmation", range(9, 42))):
        for method in methods:
            for history in ("plain", "gather", "both"):
                for condition in ("intact", "substituted", "both"):
                    rs = [
                        r
                        for (n, h, c, m), r in full.items()
                        if n in ranks
                        and m == method
                        and history in (h, "both")
                        and condition in (c, "both")
                    ]
                    rows.append(
                        {
                            "sample": label,
                            "method": method,
                            "history": history,
                            "condition": condition,
                            "n": len(rs),
                            "overlap": sum(
                                int(r["training_design_overlap"]) for r in rs
                            ),
                            "class_correct": sum(int(r["correct"]) for r in rs),
                            "equal_selected": sum(r["selected"] == "0" for r in rs),
                            "gather_selected": sum(r["selected"] == "1" for r in rs),
                            "undecided": sum(r["selected"] == "" for r in rs),
                            "supported": sum(int(r["supported"]) for r in rs),
                            "repair": sum(int(r["repair"]) for r in rs),
                            "edit": sum(int(r["edit"]) for r in rs),
                            "joint": sum(int(r["joint"]) for r in rs),
                        }
                    )
        for m, base in (
            ("model", "received_ruler"),
            ("model_upper", "received_ruler"),
            ("archived_class", "model_upper"),
            ("bit_model_upper", "bit_received_ratio"),
            ("bit_model_upper", "bit_midrange"),
        ):
            delta = []
            won = lost = 0
            message_matches = 0
            comparable = 0
            for n in ranks:
                changes = []
                for h in ("plain", "gather"):
                    for c in ("intact", "substituted"):
                        r, b = full[n, h, c, m], full[n, h, c, base]
                        v = int(r["joint"]) - int(b["joint"])
                        changes.append(v)
                        won += int(v > 0)
                        lost += int(v < 0)
                        if r.get("emitted_symbol") and b.get("emitted_symbol"):
                            comparable += 1
                            message_matches += int(
                                r["emitted_symbol"] == b["emitted_symbol"]
                            )
                delta.append(np.mean(changes))
            rng = np.random.default_rng(20261204)
            samples = rng.choice(delta, size=(10000, len(delta))).mean(axis=1) * 100
            lo, hi = np.percentile(samples, [2.5, 97.5])
            diff.append(
                {
                    "sample": label,
                    "method": m,
                    "baseline": base,
                    "ranks": len(ranks),
                    "gains": won,
                    "losses": lost,
                    "net_pp": 100 * np.mean(delta),
                    "paired_low_pp": lo,
                    "paired_high_pp": hi,
                    "comparable_symbols": comparable,
                    "identical_symbols": message_matches,
                }
            )
    write(a.summary, rows)
    write(a.paired, diff)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("scores", "ease", "prefix", "ease_prefix", "summary", "paired"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
