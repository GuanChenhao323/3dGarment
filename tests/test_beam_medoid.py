from collections import Counter

from scripts.select_beam_medoid import bags, vote


def test_count_and_tie():
    a, b, c = map(Counter, ("aa", "ab", "bb"))
    winner, score = vote([a, b, c], [0, -1, -2])
    assert winner == 1 and score == [0.25, 0.5, 0.25]
    assert vote([a, a], [1, 2])[0] == 1
    assert vote([a, a], [0, 0])[0] == 0
    assert vote([a], [0]) == (0, [0.0])
    assert vote([a, Counter("a")], [0, 0])[1] == [2 / 3, 2 / 3]


def test_no_names_starts_or_endpoint_order():
    x = ({"p": 4, "q": 3}, [(("p", 0), ("q", 1), 1), (("p", 1), ("q", 0), 1)])
    y = ({"b": 3, "a": 4}, [(("b", 1), ("a", 3), 1), (("b", 2), ("a", 2), 1)])
    assert bags(x) == bags(y)
    assert bags(x) != bags((x[0], [(*s[:2], 0) for s in x[1]]))


def test_trace_credit_on_shared_and_replaced_keys():
    from scripts.grade_beam_medoid import transitions

    old = {
        1: (True, "other"),
        2: (False, "none"),
        3: (True, "modal"),
        4: (True, "other"),
    }
    new = {
        1: (True, "none"),
        2: (True, "other"),
        3: (False, "none"),
        5: (True, "modal"),
    }
    assert transitions(6, old, new) == {
        "reference": 6,
        "shared": 3,
        "lost": 1,
        "added": 1,
        "repaired": 1,
        "harmed": 1,
        "lost_modal": 1,
        "added_modal": 1,
        "lost_other": 2,
        "added_other": 1,
    }
