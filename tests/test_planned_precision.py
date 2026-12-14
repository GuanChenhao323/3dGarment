"""Separate numerical requests from incorrect role and donor guesses."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")
from exchange_planned_errors import exchange
from probe_planned_precision import commands, rounded


def test_partition_and_grid():
    a, b = ("a", 0), ("b", 0)
    predicted = [
        ["gather", a, b, 1.11],
        ["gather", a, b, 1.35],
        ["seam_equal", a, b],
        ["ease", a, b, 0.05],
        ["gather", a, b, 1.4],
    ]
    declared = [
        ["gather", a, b, 1.225],
        ["gather", b, a, 1.4],
        ["ease", a, b, 0.03],
        ["ease", a, b, 0.13],
        ["gather", a, b, 1.1],
    ]
    z = exchange(predicted, declared)
    assert z["values"] == [declared[0], *predicted[1:3], *declared[3:]]
    assert z["mismatched"] == [predicted[0], *declared[1:3], *predicted[3:]]
    grids, n = commands(z)
    assert n == 1 and grids["continuous"] == [declared[0], *predicted[1:]]
    assert grids["twentieth"][0][3] == 1.25
    assert all(p[1:] == predicted[1:] for p in grids.values())
    assert rounded(1.2, "0.2") == 1.3
    assert rounded(1.1, "0.05") == 1.1
    with pytest.raises(ValueError, match="Address mismatch"):
        exchange([["seam_equal", a, b]], [["seam_equal", a, ("c", 0)]])


def test_zero_target_keeps_operation_and_original_cap():
    from target_ease_endpoint import target

    a, b = ("A", 0), ("B", 0)
    ops = [["seam_equal", a, b], ["ease", b, a, 0.08], ["gather", a, b, 1.18]]
    assert target(ops) == [ops[0], ["ease", b, a, 0.0], ops[2]]
    assert ops[1][-1] == 0.08
