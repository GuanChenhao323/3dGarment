import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")
from decode_shared_amounts import GRID, choose, decide, masses
from learn_gather_bindings import compile_plan, resolve


def test_mass_uses_target_denominator_and_boundary():
    grid = np.array([1.5, 2.0])
    q = masses(np.array([[0.75, 0.25]]), np.array([12.0]), grid)
    np.testing.assert_allclose(q, [[1.0, 0.25]])
    with pytest.raises(ValueError):
        masses(np.array([[0.5, 0.5]]), np.array([0.0]), grid)


def test_joint_discourages_sacrificing_one_seam():
    grid = np.array([1.2, 1.6])
    q = np.array([[0.99, 0.45], [0.01, 0.45]])
    assert choose(q, [1.2, 1.6], True, grid) == 1.6
    assert choose(q, [1.2, 1.6], False, grid) == 1.2
    assert choose(np.ones_like(q), [1.6, 1.6], True, grid) == 1.6


def test_legal_empty_and_permuted_groups():
    k = len(GRID)
    assert resolve(
        decide([0], compile_plan([0], []), np.zeros((0, k)), np.array([]), 7)["joint"]
    ) == [0]
    codes = [["gather", 0, 1.3], 0, ["gather", 1, 1.7], ["gather", 0, 1.4]]
    plan = compile_plan(codes, [0, 0, 1])
    z = decide(codes, plan, np.eye(k)[:3], np.array([100.0, 400.0, 70.0]), 119)
    assert resolve(z["original"]) == codes and z["median"] == plan
    assert len(z["single"]["values"]) == 3
    assert len(z["shuffle"]["values"]) == len(z["joint"]["values"]) == 2
    assert z["joint"]["slots"] == z["sum"]["slots"] == plan["slots"]
