import pytest
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from audit_external_search import linear, measure
from beam_anonymous import search
from trace_panel_search import edges, ordered, partners, survival, teacher, trace
from train_port_stream import Plan


def graph():
    return {"p": 3, "q": 4}, [(("p", 0), ("q", 0), 1), (("p", 2), ("q", 2), 0)]


def test_arbitrary_starts():
    g = graph()
    canonical = ordered(g, True)
    assert canonical == [OPEN, FREE, OPEN, NEXT, CLOSE + 1, FREE, CLOSE, FREE, END]
    other = [FREE, OPEN + 2, FREE, OPEN + 3, NEXT, CLOSE + 1, CLOSE, FREE, END]
    assert survival(g, linear(other))["panel2"]
    for cut, expected in ((3, 0), (4, 1), (5, 2), (8, 3), (9, 4)):
        assert sum(survival(g, linear(other[:cut])).values()) == expected
    # The first ring repeats every two edges, so the other pointer is
    # equivalent under a half turn. A fifth free edge breaks this symmetry.
    other[5] = CLOSE
    assert survival(g, linear(other))["panel2"] == 1
    g[0]["q"] = 5
    path = ordered(g, True)
    assert survival(g, linear(path))["panel2"] == 1
    path[4] = CLOSE
    assert not survival(g, linear(path))["edges2"]


def test_self_join_and_live_pointer():
    g = ({"a": 4, "b": 3}, [(("a", 0), ("a", 2), 0), (("a", 1), ("b", 2), 0)])
    stack = []
    assert list(edges("a", 4, 0, stack, partners(g))) == [OPEN, OPEN, CLOSE + 1, FREE]
    assert stack == [("b", 2)]
    assert survival(g, linear(ordered(g, False)))["panel2"]


def test_no_fake_completion():
    g = graph()
    t = ordered(g, True)
    assert not survival(g, linear(t[:-1] + [NEXT]))["panel2"]
    with pytest.raises(ValueError):
        partners(({"a": 321}, g[1]))


def test_observe_real_search():
    torch.manual_seed(92)
    torch.set_num_threads(1)
    net = Plan(5).eval()
    with torch.no_grad():
        net.next_event.weight.zero_()
        net.next_event.bias.fill_(-12)
        for a, v in ((END, 5), (CLOSE, 4), (OPEN, 3), (FREE, 2), (NEXT, 1)):
            net.next_event.bias[a] = v
    x = torch.randn(2, 5)
    preds = search(net, x)
    assert preds[0]
    trees = trace(net, x, preds)
    assert trees[0] and trees[1]
    wrong = [[], []]
    with pytest.raises(ValueError):
        trace(net, x, wrong)
    refs = [ordered(graph(), False)] * 2
    grades = teacher(net, x, refs)
    assert measure(graph(), trees[0], preds[0], grades[0])["legal"]
    assert [r[0] for r in grades[0]] == refs[0]
