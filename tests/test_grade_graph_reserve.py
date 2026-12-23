from itertools import product

from experiments.structure import grade_graph_reserve as g


def test_anonymous_quota_for_all_short_profiles():
    for n in range(1, 10):
        for flags in product([0, 1], repeat=n):
            entries = [
                {"class": j, "novel": v} for j, v in enumerate(flags) for _ in range(2)
            ]
            expected = g.verify_choice(entries)
            assert expected == g.src.select(entries)
            indices = expected["reserve"]
            assert len(indices) == min(4, n)
            assert indices[0] == 0 and indices == sorted(indices)
            assert sum(entries[j]["novel"] for j in indices) >= min(2, sum(flags))


def test_multigraph_not_just_degrees():
    def raw(edges):
        return dict.fromkeys(range(6), 3), [((a, 0), (b, 0), 0) for a, b in edges]

    cat = g.Verify()
    v = cat.index(raw([(i, (i + 1) % 6) for i in range(6)]))
    assert v == cat.index(raw([(i, (i + 5) % 6) for i in range(6)]))
    assert v != cat.index(raw([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3)]))
    assert cat.index(raw([(0, 1)])) != cat.index(raw([(0, 1), (0, 1)]))
    assert cat.index(raw([(0, 1)])) != cat.index(raw([(0, 0)]))


def test_reserve_gate_includes_full_losses():
    full = {m: {"four_graph": 350, "four_exact": 240, "cap": 0} for m in g.src.ARMS}
    novel = {m: {"four_graph": 3} for m in g.src.ARMS}
    novel["reserve"]["four_graph"] = 7
    novel["anonymous"]["four_graph"] = 6
    pool = {"n": 42, "pool_hit": 20}
    assert g.gate(full, novel, pool) == {
        "reserve": 1,
        "anonymous": 1,
        "proposal_gap": 1,
    }
    full["reserve"]["four_graph"] = 344
    assert not g.gate(full, novel, pool)["reserve"]
    full["anonymous"]["cap"] = 1
    assert not g.gate(full, novel, pool)["anonymous"]
