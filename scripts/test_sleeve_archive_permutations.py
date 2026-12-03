"""Reassign the observed messages without replacement within each registered garment block."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from score_swapped_sleeve_cells import unpack


def evaluate(path, n, seed, draws):
    symbols, grades = unpack(path, n)
    ids = sorted(symbols)
    groups = defaultdict(list)
    for i, (b, rank) in enumerate(ids):
        groups[b].append(i)
    c = np.asarray([symbols[g] for g in ids])
    y = np.array([[grades[g, b][0] for b in range(8)] for g in ids])
    ix = np.arange(n)
    matched = int(y[ix, c].sum())
    max_possible = int(y.max(axis=1).sum())
    rng = np.random.default_rng(seed)
    exceed = 0
    summed = 0
    for start in range(0, draws, 1024):
        batch = min(1024, draws - start)
        codes = np.broadcast_to(c, (batch, n)).copy()
        for members in groups.values():
            codes[:, members] = rng.permuted(codes[:, members], axis=1)
        counts = y[ix, codes].sum(axis=1)
        exceed += int(np.count_nonzero(counts >= matched))
        summed += int(counts.sum())
    return {
        "designs": n,
        "blocks": len(groups),
        "matched": matched,
        "oracle_over_eight": max_possible,
        "permutations": draws,
        "exceed_or_tie": exceed,
        "p_add_one": (exceed + 1) / (draws + 1),
        "permuted_mean": summed / draws,
        "seed": seed,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("validation", "official", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    rows = [
        evaluate(f, n, 20261203 + n, 100000)
        for f, n in ((a.validation, 43), (a.official, 24))
    ]
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows(rows)
