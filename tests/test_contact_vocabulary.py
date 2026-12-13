from anonymous_pattern import NEXT
from audit_external_search import linear
from contact_vocabulary import contacts
from trace_panel_search import survival
from train_contact_order import arrange


def test_rotation_and_panel_swap():
    g = (
        {"a": 4, "b": 5, "c": 3},
        [(("a", 1), ("b", 3), 0), (("b", 0), ("a", 2), 1), (("c", 2), ("a", 0), 1)],
    )
    x = (
        {"x": 5, "y": 4, "z": 3},
        [(("x", 2), ("y", 3), 0), (("y", 2), ("x", 0), 1), (("y", 1), ("z", 2), 0)],
    )
    assert sorted(k for k, _ in contacts(g)) == sorted(k for k, _ in contacts(x))
    for k, w in contacts(g):
        assert survival(x, linear(k))["panel2"]
        assert survival(g, linear(w))["panel2"]
    seq = arrange(g, ["a", "b", "c"])
    assert list(contacts(g)[0][1]) == seq[:11]


def test_external_openings_and_self_seams():
    g = ({"a": 5, "b": 3}, [(("b", 1), ("a", 2), 1), (("a", 0), ("a", 1), 1)])
    key, seq = contacts(g)[0]
    assert list(seq) == arrange(g, ["a", "b"])
    more = ({**g[0], "c": 3}, g[1])
    assert contacts(more)[0][0] == key[:-1] + bytes([NEXT])
    assert contacts((g[0], g[1][:1]))[0][0] != key
    assert not contacts((g[0], g[1][1:]))
