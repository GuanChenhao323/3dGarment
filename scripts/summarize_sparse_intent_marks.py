"""Compute certificate lower bounds and paired command counts for sparse sleeve changes."""

import argparse
import csv
from itertools import combinations, product
from pathlib import Path

MASKS = ("plain", "left", "right", "both")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def colors(edges):
    for k in range(1, 5):
        if any(
            all(c[i] != c[j] for i, j in edges) for c in product(range(k), repeat=4)
        ):
            return k
    raise ValueError("Invalid conflict graph")


def write(path, rows):
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(pair_rows, command_rows):
    graph, performance = [], []
    expected = {(str(r), str(h)) for r in range(1, 5) for h in range(2)}
    for data in (pair_rows, command_rows):
        if {(r["rank"], r["half"]) for r in data} != expected:
            raise ValueError("Incomplete garment-length groups")
    for rank, half in sorted(expected):
        pairs = [p for p in pair_rows if (p["rank"], p["half"]) == (rank, half)]
        if len(pairs) != 6 or {(p["a"], p["b"]) for p in pairs} != set(
            combinations(MASKS, 2)
        ):
            raise ValueError("Not all source pairs were scored")
        cmds = [c for c in command_rows if (c["rank"], c["half"]) == (rank, half)]
        for name, indices in (
            ("symmetric_receipts", (0, 3)),
            ("all_receipts", range(4)),
        ):
            pooled = set()
            conditional = []
            cases = {
                (MASKS[r], MASKS[s])
                for r in indices
                for s in range(4)
                if (r ^ s).bit_count() <= 1
            }
            for rx in indices:
                edges = set()
                for p in pairs:
                    a, b = MASKS.index(p["a"]), MASKS.index(p["b"])
                    if (
                        int(p["incompatible"])
                        and max((rx ^ a).bit_count(), (rx ^ b).bit_count()) <= 1
                    ):
                        edges.add((a, b))
                pooled.update(edges)
                conditional.append(colors(edges))
            graph.append(
                {
                    "rank": rank,
                    "half": half,
                    "receipts": name,
                    "conflict_edges": len(pooled),
                    "before_damage_lower": colors(pooled),
                    "known_receipt_lower": max(conditional),
                    "before_damage_upper_known_length": 3
                    if name == "symmetric_receipts"
                    else 4,
                    "known_receipt_upper_known_length": 3,
                }
            )
            for method in ("receipt", "symmetric", "mask"):
                rows = [
                    c
                    for c in cmds
                    if c["method"] == method
                    and c["receipt"] in [MASKS[i] for i in indices]
                ]
                if (
                    len(rows) != len(cases)
                    or {(c["receipt"], c["truth"]) for c in rows} != cases
                ):
                    raise ValueError("Incomplete end-to-end conditions")
                clean = [c for c in rows if c["receipt"] == c["truth"]]
                dirty = [c for c in rows if c["receipt"] != c["truth"]]
                performance.append(
                    {
                        "rank": rank,
                        "half": half,
                        "receipts": name,
                        "method": method,
                        "clean_n": len(clean),
                        "clean_pass": sum(int(c["joint"]) for c in clean),
                        "damaged_n": len(dirty),
                        "damaged_pass": sum(int(c["joint"]) for c in dirty),
                        "failed_fit": sum(c["fitted"] == "" for c in rows),
                        "wrong_mask": sum(c["selected"] != c["truth"] for c in rows),
                    }
                )
    return graph, performance


def run(a):
    bounds, tasks = summarize(read(a.pairs), read(a.commands))
    write(a.bounds, bounds)
    write(a.tasks, tasks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pairs", "commands", "bounds", "tasks"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
