from types import SimpleNamespace

import pytest

from experiments.structure.sewn_neighbors import cycles, histograms


def test_cycle_includes_wrap_loop_and_singleton():
    a = SimpleNamespace(atoms=[("p", "p", 0, 2, 1), ("p", "q", 1, 3, 2)])
    assert dict(cycles(a, [0, 1])) == {"p": [(0, 2), (2, 1), (1, 0)], "q": [(3, 3)]}
    h = histograms(a, [[0], [0, 1]])
    assert h["p"][0] == [[0, 1, 1], [0, 2, 1], [1, 0, 2], [2, 1, 1]]
    assert h["q"][0] == h["q"][1] == [[3, 3, 1]]
    with pytest.raises(ValueError):
        list(cycles(a, [0, 0]))
