"""Upper-bound recoverable sparse-history commands at each pre-damage alphabet size."""

import argparse
from functools import cache
from itertools import combinations, product
from pathlib import Path

from summarize_sparse_intent_marks import MASKS, read, summarize, write


def capacity(pair_rows, receipts, budget):
    # Giving the receiver the exact private length strengthens this upper bound.
    conflicts = {
        frozenset((MASKS.index(r["a"]), MASKS.index(r["b"])))
        for r in pair_rows
        if r["incompatible"] == "1"
    }

    @cache
    def possible(nodes):
        for size in range(len(nodes), -1, -1):
            if any(
                all(frozenset(edge) not in conflicts for edge in combinations(group, 2))
                for group in combinations(nodes, size)
            ):
                return size
        raise AssertionError("An empty group is compatible")

    best = 0
    for encoding in product(range(budget), repeat=4):
        # Symbol renaming has no effect.
        if encoding[0] != 0:
            continue
        count = 0
        for rx in receipts:
            for label in range(budget):
                nodes = tuple(
                    i
                    for i in range(4)
                    if (rx ^ i).bit_count() <= 1 and encoding[i] == label
                )
                count += possible(nodes)
        best = max(best, count)
    return best


def run(a):
    pairs, commands = read(a.pairs), read(a.commands)
    summarize(pairs, commands)  # Check completeness before counting candidate decoders.
    rows = []
    for rank in map(str, range(1, 5)):
        for half in ("0", "1"):
            pc = [r for r in pairs if (r["rank"], r["half"]) == (rank, half)]
            c = {
                (r["truth"], r["receipt"], r["method"]): r
                for r in commands
                if (r["rank"], r["half"]) == (rank, half)
            }
            for name, receipts in (
                ("symmetric_receipts", (0, 3)),
                ("all_receipts", range(4)),
            ):
                for budget, method in enumerate(
                    ("receipt", "left_bit", "symmetric", "mask"), 1
                ):
                    upper = capacity(pc, receipts, budget)
                    passed = clean = dirty = 0
                    for rx in receipts:
                        for truth in range(4):
                            change = rx ^ truth
                            if change.bit_count() > 1:
                                continue
                            # Trust the right sleeve; restore only the source left bit.
                            # With at most one substitution, this selects an already executed cut.
                            used = (
                                ("mask" if change == 1 else "receipt")
                                if method == "left_bit"
                                else method
                            )
                            row = c[MASKS[truth], MASKS[rx], used]
                            expected = (truth & 1) | (rx & 2)
                            if (
                                method == "left_bit"
                                and row["selected"] != MASKS[expected]
                            ):
                                raise ValueError(
                                    "Cannot replay the left-bit prediction"
                                )
                            ok = int(row["joint"])
                            passed += ok
                            clean += ok * (change == 0)
                            dirty += ok * (change != 0)
                    if passed > upper:
                        raise ValueError(
                            "An executed decoder exceeded the conflict bound"
                        )
                    rows.append(
                        {
                            "rank": rank,
                            "half": half,
                            "receipts": name,
                            "symbols": budget,
                            "method": method,
                            "commands": len(receipts) * 3,
                            "upper": upper,
                            "achieved": passed,
                            "clean_pass": clean,
                            "damaged_pass": dirty,
                        }
                    )
    write(a.out, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pairs", "commands", "out"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
