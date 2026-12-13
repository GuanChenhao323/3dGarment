import numpy as np
import pytest
from pool_gather_laws import adjacent, links, partition, pooled
from train_inverse_gather import GRID, choose


def test_only_same_roles_are_adjacent():
    g = {
        "panels": [{"name": a, "edges": [0] * 4} for a in "abc"],
        "stitches": [[["a", 0], ["b", 0]], [["a", 3], ["c", 1]], [["b", 2], ["a", 1]]],
    }
    assert adjacent(g, [(0, 0), (1, 0), (2, 0)]) == [[0, 1], [2]]
    assert adjacent(g, [(0, 0), (1, 0), (2, 1)]) == [[0, 1, 2]]


def test_longest_is_tightest():
    p = np.zeros((2, len(GRID)))
    p[0, 55] = p[1, 80] = 1
    v = pooled(p, [10, 180], [[0, 1]])
    assert v == [choose(p.mean(0), 180)["window"]] * 2
    assert pooled(p, [10, 180], [[0], [1]]) == [1 / GRID[55], 1 / GRID[80]]
    with pytest.raises(ValueError):
        pooled(p, [10, 180], [[1], [1]])


def test_nonadjacent_equal_values():
    assert links(partition([2, 1, 2])) == {(0, 2)}
