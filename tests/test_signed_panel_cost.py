from itertools import permutations

import pytest

from experiments.structure import signed_panel_cost as s


def test_one_common_map_required():
    a = s.graph.port_system({"a": [0], "b": [0]}, [(("a", 0), ("b", 0), 1)])
    x = s.solve(
        a,
        a,
        {(k, j): int(k != j) for k in "ab" for j in "ab"},
        lambda m: (m["a", 0][0] == "a", m["a", 0][0] == "b"),
    )
    assert x["both"] is None
    assert x["rules"][0] == 0 and x["length"][0] == 2


def test_component_permutation_matches_exhaustive():
    keys = "abcdx"
    a = s.graph.port_system(
        {k: [0] for k in keys}, [((u, 0), (v, 0), 0) for u, v in ("ab", "cd")]
    )
    price = {
        (u, v): (11 * i + j * 7 + i * j) % 13
        for i, u in enumerate(keys)
        for j, v in enumerate(keys)
    }

    def test(m):
        return all(k != "a" or v == "d" for (k, _), (v, _) in m.items()), all(
            k != "b" or v != "b" for (k, _), (v, _) in m.items()
        )

    result = s.solve(a, a, price, test)
    candidates = {k: [] for k in s.MODES}
    for perm in permutations(keys):
        panels = dict(zip(keys, perm, strict=True))
        m = {k: (panels[k[0]], 0) for k in a[2]}
        if not s.graph.signed(a, a, panels, m):
            continue
        ok, fit = test(m)
        for k, yes in zip(s.MODES, (True, ok, fit, ok and fit), strict=True):
            if yes:
                candidates[k].append(sum(price[k, v] for k, v in panels.items()))
    for k, x in result.items():
        assert x[0] == min(candidates[k])


def test_orientation():
    def loop(f):
        return s.graph.port_system({"x": [4, 3, 1]}, [(("x", 4), ("x", 1), f)])

    assert not list(s.options(loop(1), loop(0), ["x"], ["x"]))
    assert len(list(s.options(loop(1), loop(1), ["x"], ["x"]))) == 2
    with pytest.raises(ValueError):
        s.tables([])
