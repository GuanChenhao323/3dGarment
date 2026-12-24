import numpy as np

from experiments.structure import verify_signed_costs as m


def test_impossible_and_finite():
    a = np.ones((8, 2, 2))
    b = a.copy()
    a[1, 0, 0] = np.inf
    a[1, 1, 0] = np.inf
    a[2, 0, 0] = 200
    a[2, 0, 1] = np.inf
    result = m.costs([a, b])
    assert (
        result["order"] == 4 and result["length"] == 203 and np.isinf(result["rules"])
    )


def test_alternative_roots_and_isolated_panel():
    keys = {"a": [5], "b": [7], "c": [0]}
    a = m.old.graph.port_system(keys, [(("a", 5), ("b", 7), 0)])

    def check(x):
        return [not x or x["a", 5] == ("b", 7)] * 8

    price = {(x, y): int(x != y) for x in keys for y in keys}
    assert set(m.costs(m.enumerate_blocks(a, a, price, check)).values()) == {2}
