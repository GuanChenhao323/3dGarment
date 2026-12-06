"""Verify the finite erased-amount lower bound from the two archived scalar tables."""

import argparse
import csv
import json
from itertools import combinations
from math import isclose, isfinite
from pathlib import Path


SIZE = 65
METHODS = {"six": 63, "prefix": 95}


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def distance(value):
    if value == "":
        return None
    mm = float(value)
    if not isfinite(mm) or mm < 0:
        raise ValueError("Distance must be nonnegative and finite")
    return mm


def clique_witness(edges):
    """Return a checked clique. Its cardinality need not be optimal."""
    best = []
    for first in sorted(edges):
        chosen = [first]
        candidates = edges[first].copy()
        while candidates:
            v = max(candidates, key=lambda k: (len(edges[k] & candidates), -k))
            chosen.append(v)
            candidates &= edges[v]
        if len(chosen) > len(best):
            best = sorted(chosen)
    if not all(j in edges[i] for i, j in combinations(best, 2)):
        raise ValueError("Invalid conflict witness")
    return best


def summarize(commands, pairs, side, upper):
    if not isfinite(upper) or upper <= 1:
        raise ValueError("Expected a positive fullness interval above one")
    ids = range(SIZE)
    grades = {}
    for row in read(commands):
        i, method = int(row["i"]), row["method"]
        key = (i, method)
        if i not in ids or method not in METHODS or key in grades:
            raise ValueError(f"Unexpected or repeated command {key}")
        fraction = (i + 0.5) / SIZE
        source = 1.0 + fraction * (upper - 1.0)
        if fraction != float(row["fraction"]) or source != float(row["q"]):
            raise ValueError(f"Different source bin at {key}")
        levels = METHODS[method]
        if method == "six":
            tick = round((source - 1.0) / (upper - 1.0) * levels)
            offset = 128 if side == "left" else 64
        else:
            tick = round(levels * (source - 1.0) / (upper - 1.0))
            offset = 0 if side == "left" else 95
        tick = max(1, tick)
        decoded = 1.0 + tick * (upper - 1.0) / levels
        if int(row["wire"]) != offset + tick or not isclose(
            float(row["decoded"]), decoded, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(f"Unexpected wire or decoded amount at {key}")
        passed = row["joint"]
        stages = tuple(distance(row[k]) for k in ("repair_mm", "edit_mm"))
        if passed not in ("0", "1") or (
            passed == "1" and any(d is None or d > 3.0 for d in stages)
        ):
            raise ValueError(f"Inconsistent joint grade at {key}")
        grades[key] = (passed == "1", tick)

    if len(grades) != SIZE * len(METHODS):
        raise ValueError("Missing source commands")
    edges = {i: set() for i in ids}
    gaps = {}
    for row in read(pairs):
        i, j = int(row["a"]), int(row["b"])
        if not (0 <= i < j < SIZE) or (i, j) in gaps:
            raise ValueError(f"Unexpected or repeated pair {(i, j)}")
        stages = tuple(distance(row[k]) for k in ("repair_gap_mm", "edit_gap_mm"))
        conflict = any(d is not None and d > 6.0 for d in stages)
        if row["incompatible"] != str(int(conflict)):
            raise ValueError(f"Incorrect incompatibility flag at {(i, j)}")
        gaps[i, j] = stages
        if conflict:
            edges[i].add(j)
            edges[j].add(i)
            for method in METHODS:
                a, b = grades[i, method], grades[j, method]
                if a == b and a[0]:
                    raise ValueError(
                        "One decoded response passed two conflicting targets"
                    )
    if len(gaps) != SIZE * (SIZE - 1) // 2:
        raise ValueError("Missing source pairs")

    witness = clique_witness(edges)
    excluded = [gaps[pair] for pair in combinations(witness, 2)]
    nearest = min(
        (max(d for d in ds if d is not None) for ds in excluded), default=None
    )
    repair = [ds[0] for ds in excluded]
    return {
        "side": side,
        "histories": SIZE,
        "total_pairs": len(gaps),
        "conflicting_pairs": sum(map(len, edges.values())) // 2,
        "witness_indices": witness,
        "witness_size": len(witness),
        "fixed_amount_bits_at_least": (len(witness) - 1).bit_length(),
        "witness_min_repair_mm": min(repair) if repair and None not in repair else None,
        "witness_min_max_stage_mm": nearest,
        "shared_response_worst_mm_at_least": (
            nearest / 2 if nearest is not None else None
        ),
        "passed": {m: sum(grades[i, m][0] for i in ids) for m in METHODS},
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("commands", type=Path)
    p.add_argument("pairs", type=Path)
    p.add_argument("--side", choices=("left", "right"), required=True)
    p.add_argument("--upper", type=float, default=2.0)
    args = p.parse_args()
    print(
        json.dumps(
            summarize(args.commands, args.pairs, args.side, args.upper), indent=2
        )
    )
