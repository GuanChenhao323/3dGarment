from experiments.structure.two_material_values import feasible, solve


def test_two_gather_values():
    terms = [
        ("gather", True, 1.2, 100),
        ("gather", False, 1.6, 100),
        ("ease", True, 0.05, 200),
    ]
    assert set(solve((1, {(0, 0): {3}}, terms))) == {"GG"}
    assert set(solve((1, {(0, 0): {5}}, terms))) == {"EG"}
    assert set(solve((1, {(0, 0): {3, 5}}, terms))) == {"GG", "EG"}
    assert solve((1, {(0, 0): {7}}, terms)) == {}
    assert solve((1, {}, terms)) is None


def test_permutation_cannot_reuse_components():
    edges = {(0, 0): {0}, (1, 0): {0}, (0, 1): {2}, (1, 1): {1}}
    assert not feasible(2, edges, 0)
    assert feasible(2, edges, 2) and feasible(2, edges, 1)


def test_touching_windows_cover_both():
    terms = [("ease", True, 0.0, 24), ("ease", False, 0.25, 30)]
    assert solve((1, {(0, 0): {3}}, terms)) == {"E": ["1/8"]}
