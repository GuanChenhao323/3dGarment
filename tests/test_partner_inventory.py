from partner_inventory import choose, decision, evaluate, named

N = ("a", "b", "c")
A = (("a", "b", 1),)
B = (("a", "c", 1),)
C = (("a", "b", 2), ("b", "b", 1))
D = (("a", "b", 1), ("a", "c", 1))


def test_sorted_names_keep_isolates_and_count_loops():
    assert named(
        (
            {0: 3, 1: 4, 2: 3},
            [((0, 0), (1, 0), 0), ((1, 1), (0, 2), 1), ((1, 2), (1, 3), 0)],
        ),
        ["c", "b", "a"],
    ) == (N, C)


def test_frequency_pools_before_tie_breaking():
    assert choose({A: 2, C: 2, B: 3}, B) == A
    assert choose({D: 4, A: 1, C: 3}, D) == C
    assert choose({}, D) == D


def test_distinct_names_can_be_anonymous_aliases():
    z = evaluate((N, A), (N, B), {A: 1, B: 2, C: 3})
    assert z["adj_named_both"] == z["adj_aliases"] == z["adj_base"] == 1
    assert z["adj_distinct"] == 0 and z["graph_distinct"] == z["graph_loss"] == 1
    z = evaluate((N, D), (N, B), {A: 5})
    assert z["adj_named_neither"] == z["adj_anon_target_only"] == z["adj_gain"] == 1


def test_registration_thresholds():
    assert [
        decision({"adj_named_both": a, "adj_named_target_only": b})["next"]
        for a, b in [(30, 29), (29, 30), (29, 29)]
    ] == ["instructions", "combinations", "links"]
