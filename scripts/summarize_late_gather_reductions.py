"""Verify geometric witnesses and message sizes for nested menus of allowed reductions."""

import argparse
import csv
from bisect import bisect_left
from itertools import combinations
from math import isfinite
from pathlib import Path


N = 257
BASE = 1 + 3 / 64
STEP = 2**-16


def records(path, indices):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["index"]) for row in rows] != list(indices):
        raise ValueError(f"Unexpected target indices in {path}")
    return rows


def verify(witness, stages=None):
    gaps = {}
    for row in records(witness, range(1, N)):
        k = int(row["index"])
        if (
            int(row["pairs"]) != N - k
            or float(row["active_target"]) != 1 + k * STEP + 0.05
        ):
            raise ValueError("Difference class does not match the source grid")
        mm = float(row["placed_gap_mm"]) if row["placed_gap_mm"] else None
        if mm is not None and (not isfinite(mm) or mm < 0):
            raise ValueError("Invalid target separation")
        if row["incompatible"] != str(int(mm is not None and mm > 6.0)):
            raise ValueError("Conflict flag disagrees with the measured separation")
        gaps[k] = mm
    print(
        "separated pairs",
        sum(N - k for k, g in gaps.items() if g is not None and g > 6),
        "of",
        N * (N - 1) // 2,
    )
    print(
        "smallest measured separation (mm)",
        min((v for v in gaps.values() if v is not None), default=None),
    )
    passed = {}
    if stages is not None:
        for stage, path in zip(("repair", "reduce", "increase"), stages, strict=True):
            for row in records(path, range(N)):
                i = int(row["index"])
                positive = stage != "repair" and i > 0
                if stage == "repair":
                    target, decoded, reply = BASE + i * STEP, BASE + 128 * STEP, ""
                elif positive:
                    inc = 0.05 if stage == "increase" else 0.0
                    target, decoded, reply = (
                        1 + i * STEP + inc,
                        1 + 128 * STEP + inc,
                        "1",
                    )
                else:
                    target, decoded, reply = 1.0, 1.0, "0"
                if (float(row["target"]), float(row["decoded"]), row["reply"]) != (
                    target,
                    decoded,
                    reply,
                ):
                    raise ValueError("Wrong receiver output or target")
                values = [
                    float(row[key]) if row[key] else None
                    for key in ("flat_mm", "placed_mm")
                ]
                if any(v is not None and (not isfinite(v) or v < 0) for v in values):
                    raise ValueError("Invalid geometric grade")
                grade = row["pass"]
                if grade not in ("0", "1") or (
                    grade == "1" and any(v is None or v > 3 for v in values)
                ):
                    raise ValueError("Inconsistent native pass flag")
                passed[stage, i] = grade == "1"
    for m in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        # Right-inclusive bins for the source; an exact tie is flattened by reduction.
        cutoffs = [(i + 1) * 256 // m - 1 for i in range(m)]
        leaders = [0] + [k + 1 for k in cutoffs]
        certified = True
        for a, b in combinations(range(m + 1), 2):
            i, j, cutoff = leaders[a], leaders[b], cutoffs[a]
            if not i <= cutoff < j:
                raise ValueError("Invalid separating request")
            gap = gaps[j - cutoff]
            certified &= gap is not None and gap > 6.0
        fields = [
            "cutoffs",
            m,
            "witness_classes",
            len(leaders) if certified else "uncertified",
            "lower_bits",
            m.bit_length() if certified else "uncertified",
        ]
        if passed:
            successful = 0
            for i in range(N):
                packet = bisect_left(cutoffs, i)
                for j, cutoff in enumerate(cutoffs):
                    diff = max(0, i - cutoff)
                    if (packet > j) != (diff > 0):
                        raise ValueError(
                            "The class decoder gives a wrong survival answer"
                        )
                    successful += int(
                        passed["repair", i]
                        and passed["reduce", diff]
                        and passed["increase", diff]
                    )
            fields.extend(
                ["executed_pass", successful, "of", N * m, "class_bits", m.bit_length()]
            )
        print(*fields)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("witness", type=Path)
    p.add_argument(
        "--stages", nargs=3, type=Path, metavar=("REPAIR", "REDUCE", "INCREASE")
    )
    a = p.parse_args()
    verify(a.witness, a.stages)
