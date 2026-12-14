"""Unsigned support distinguishes sewing order from cutting up a free edge."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")
from partition_planned_support import Inventory


def ring(word, flip=0):
    links = []
    for i, v in enumerate(word):
        if v != "-":
            links.append((("core", i), (v, word[:i].count(v)), flip))
    return {"core": len(word), "A": 3, "B": 3}, links


def test_nested_support():
    inventory = Inventory()
    inventory.add(ring("AABB-"))
    assert inventory.level(ring("-AABB", 1)) == "seen"
    assert inventory.level(ring("AABB---")) == "new_splits"
    assert inventory.level(ring("AA-BB-")) == "new_gaps"
    assert inventory.level(ring("ABAB-")) == "new_order"
    assert inventory.level(ring("AAB--")) == "new_graph"
    sizes, seams = ring("AABB-")
    assert inventory.level(({**sizes, "isolated": 4}, seams)) == "new_graph"
