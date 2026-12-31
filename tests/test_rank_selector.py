from experiments.structure.rank_selector import indices, select


def test_common_and_separate():
    offers = {3: {"a": 6, "b": -3}, 5: {"a": 1, "b": 4}, 1: {"a": -1, "b": -2}}

    def value(p, x):
        return x

    def flipped(p, x):
        return -x

    m = {"a": 0, "b": 0}
    r = select(m, offers, value, flipped)
    assert r == {
        "common": {"a": (1, 5), "b": (4, 5)},
        "separate": {"a": (6, 3), "b": (4, 5)},
        "subset": {"a": (6, 3)},
        "shift": {"a": (-1, 1), "b": (-2, 1)},
    }
    assert select(m, {4: {"a": 3, "b": -3}}, value, flipped)["common"] == {}
    assert select(m, {3: {"a": 1}, 1: {"b": 1}}, value, flipped)["common"] == {
        "b": (1, 1)
    }
    tab, n = indices(
        {"keys": [["a", "b"], ["a"]], "vocab": [[[], []], [[], [1, 0, 1]]]}
    )
    assert tab == {("a", (3, (0, 2))): 3} and n == 4
