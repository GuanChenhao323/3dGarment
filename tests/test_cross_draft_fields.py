from experiments.structure.cross_draft_fields import blocks, policies, pool


def test_port_permutation():
    g = {"stitches": [[["b", 3], ["a", 4], 1], [["a", 2], ["b", 5], 0]]}
    other = {
        "stitches": [[["a", 1], ["b", 8], 0], [["a", 3], ["b", 1], 1]],
        "relations": [["gather", 0, 1.2], ["ease", 0, 0.05]],
    }
    assert blocks(g).keys() == blocks(other).keys()
    bank = pool({2: other, 6: {**other, "relations": [0, 0]}})
    item = {
        "graph": g,
        "votes": {
            "ordinal": {"ops": [["ease", 1, 0.07], 0]},
            "emission": {"ops": [0, 0]},
        },
    }
    h, source = policies(item, bank[2])
    assert source[0][1] == 6
    assert h["port_whole"] == [["ease", 1, 0.05], ["gather", 0, 1.2]]
    assert h["port_role"] == [["ease", 1, 0.07], ["gather", 0, 1.2]]
    assert h["port_amount"] == [["ease", 1, 0.05], 0]
    assert h["rotated_whole"] == [0, 0]
    assert h["gated_whole"] == [0, 0]


def test_incompatible_pairing_and_flip():
    g = {"stitches": [[["a", 0], ["b", 1], 0], [["a", 1], ["b", 0], 0]]}
    item = {
        "graph": g,
        "votes": {
            "ordinal": {"ops": [0, 0]},
            "emission": {"ops": [["ease", 0, 0.02]] * 2},
        },
    }
    for a, b, f in [(1, 0, 1), (0, 1, 0)]:
        source = {
            "stitches": [[["a", 0], ["b", a], f], [["a", 1], ["b", b], 0]],
            "relations": [["ease", 0, 0.02]] * 2,
        }
        h, donors = policies(item, pool({1: source})[1])
        assert donors == []
        assert h["gated_whole"] == h["port_whole"] == [0, 0]
        assert h["pooled_whole"] != [0, 0]
