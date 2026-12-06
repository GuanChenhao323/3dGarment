"""Replay repair, gather reduction, and a selective increase on the same erased sleeve."""

import argparse
from functools import cache
from math import floor
from pathlib import Path

from localize_sleeve_damage import digest
from prepare_recovered_drapes import record_json
from probe_erased_amount_bin_edges import diagnostic
from test_ambiguous_native_handoff import score
from test_published_single_gather_edits import atomic_table

from sewable.core.sleeve_prefix import (
    pack_center_unilateral,
    pack_prefix,
    unpack_center_unilateral,
    unpack_prefix,
)


SPLIT = 1.05


def lower_cells(upper):
    return max(1, min(94, round(95 * (SPLIT - 1.0) / (upper - 1.0))))


def split_wire(value, upper, index):
    boundary = SPLIT
    count = lower_cells(upper)
    lo, hi, cells, start = (
        (1.0, boundary, count, 0)
        if value <= boundary
        else (boundary, upper, 95 - count, count)
    )
    cell = min(cells - 1, floor((value - lo) / (hi - lo) * cells))
    return bytes((1 + 95 * index + start + cell,))


def split_decode(wire, bounds):
    if len(wire) != 1 or not 1 <= wire[0] <= 190:
        raise ValueError("Expected a unilateral byte")
    side, tick = divmod(wire[0] - 1, 95)
    upper = bounds[side][1]
    boundary = SPLIT
    count = lower_cells(upper)
    if tick < count:
        return 1 + (tick + 0.5) * (boundary - 1) / count
    return boundary + (tick - count + 0.5) * (upper - boundary) / (95 - count)


def states(q, cutoff, upper):
    reduced = 1.0 + max(0.0, q - cutoff)
    raised = min(upper, reduced + 0.05) if reduced > 1.0 else 1.0
    return q, reduced, raised


def evaluate(out, bounds, cut, side, decrement, stamps):
    upper = bounds[side][1]
    cutoff = 1.0 + decrement
    if not (1.005 < cutoff < 1.49 < upper and upper >= 1.5):
        raise ValueError("Requested reduction outside experimental range")
    # Decimal source values make the equality case explicit.
    sources = [
        1.02,
        *(
            round(cutoff + offset, 9)
            for offset in (-0.005, -0.001, 0.0, 0.001, 0.002, 0.005)
        ),
        1.5,
    ]
    if len(set(sources)) != 8 or not all(1.0 < q <= upper for q in sources):
        raise ValueError("Invalid registered source set")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            **stamps,
            "code": digest(Path(__file__)),
            "side": side,
            "sources": sources,
            "decrement": decrement,
            "split_point": SPLIT,
            "selective_increase": 0.05,
            "methods": ["endpoint", "center", "split"],
            "witness_offsets": [-0.001, 0.001],
        },
    )

    @cache
    def grade(response, target):
        return score(cut(response), cut(target))

    rows = []
    for q in sources:
        amounts = (q, 1.0) if side == 0 else (1.0, q)
        mask = ("10", "01")[side]
        endpoint = pack_prefix(mask, amounts, bounds)
        center = pack_center_unilateral(mask, amounts, bounds)
        split = split_wire(q, upper, side)
        truth = states(q, cutoff, upper)
        for method, wire, recovered in (
            ("endpoint", endpoint, unpack_prefix(endpoint, bounds)[side]),
            ("center", center, unpack_center_unilateral(center, bounds)[side]),
            ("split", split, split_decode(split, bounds)),
        ):
            predicted = states(recovered, cutoff, upper)
            row = {
                "source": q,
                "method": method,
                "wire": wire[0],
                "decoded": recovered,
                "survives": int(truth[1] > 1.0),
                "predicts_survival": int(predicted[1] > 1.0),
            }
            for stage, value, target in zip(
                ("repair", "reduce", "increase"), predicted, truth, strict=True
            ):
                full, flat, placed = grade(value, target)
                row[stage + "_pass"] = int(full and placed is not None and placed <= 3)
                row[stage + "_flat_mm"], row[stage + "_placed_mm"] = flat, placed
            rows.append(row)
    a, b = (states(round(cutoff + s, 9), cutoff, upper) for s in (-0.001, 0.001))
    witness = []
    for stage, x, y in zip(("repair", "reduce", "increase"), a, b, strict=True):
        full, flat, placed = grade(x, y)
        witness.append(
            {
                "stage": stage,
                "first_q": x,
                "second_q": y,
                "flat_mm": flat,
                "placed_mm": placed,
            }
        )
    atomic_table(out / "scores.csv", rows)
    atomic_table(out / "witness.csv", witness)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "cohort", "variable", "original", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--decrement", type=float, default=0.05)
    a = p.parse_args()
    frozen, bounds, cut = diagnostic(a)
    evaluate(
        a.out,
        bounds,
        cut,
        1,
        a.decrement,
        {
            "base": digest(a.original / "protocol.json"),
            "receipt": frozen["receipt"],
        },
    )
