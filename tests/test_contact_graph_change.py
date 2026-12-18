from contact_graph_change import GATES, changes, decision
from plan_contact_swap import POLICIES


def test_only_incidence_matters():
    a = [[["a", 0], ["b", 0], 1], [["b", 2], ["a", 3], 0]]
    b = [[["z", 2], ["y", 3], 1], [["z", 4], ["y", 8], 1]]
    c = [[["a", 0], ["a", 1], 0], [["b", 2], ["b", 3], 0]]
    assert not any(changes(a, b).values())
    assert changes(a, c) == {"count": False, "sizes": False, "graph": True}
    assert all(changes(a, c[:1]).values())
    assert changes(a, [[["x", 0], ["z", 0], 1], [["z", 1], ["y", 1], 1]])["sizes"]


def test_rejected_input_keeps_no_edit():
    out = decision("invalid", {"choices": dict.fromkeys(POLICIES, "host")})
    assert all(not out[m][k] for k in GATES for m in POLICIES)
