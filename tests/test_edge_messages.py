import math

import pytest
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, decode_rule
from train_edge_messages import Drawing, graph, losses, message, pack
from train_pair_readout import addresses


def sample(flag):
    seq = [OPEN + flag, FREE, FREE, NEXT, FREE, CLOSE, FREE, END]
    return seq, graph(seq, ["a", "b"], {"a": 0, "b": 1})


@pytest.mark.parametrize("flag", range(4))
def test_directed_links_follow_decoded_stitches(flag):
    seq, (edges, links) = sample(flag)
    target = addresses(seq)
    assert torch.equal(edges[links[:, :2], 7], target[:, :2])
    assert torch.equal(links[:, 2], target[:, 2])
    assert torch.equal(edges[edges[:, 4], 5], torch.arange(6))
    assert torch.equal(edges[edges[:, 6], 6], torch.arange(6))
    assert edges[links[0, 0], 3] == 1 + flag % 2
    assert edges[links[0, 1], 3] == 3 + flag % 2


def test_message_direction_and_exact_selected_amount():
    scores = torch.zeros(5, 10)
    scores[:, :5] = torch.eye(5)
    scores[:, 5:] = torch.tensor([1.0, -0.1, 3.0, 0.01, 0.45])
    scores.requires_grad_()
    x = message(scores)
    assert not x.requires_grad
    assert x[:, :5].argmax(1).tolist() == [0, 1, 2, 3, 4, 0, 2, 1, 4, 3]
    torch.testing.assert_close(x[:5, 5], x[5:, 5])
    for i, r in enumerate(scores.tolist()):
        op = decode_rule(r)
        value = (
            0 if op == 0 else math.log1p(op[2]) if op[0] == "ease" else math.log(op[2])
        )
        assert float(x[i, 5]) == pytest.approx(value)
    assert not message(scores, True)[:, 1:].any()


def test_no_cross_design_messages_and_no_target_input():
    net = Drawing(3, 2).eval()
    rows = [sample(0)[1], sample(3)[1]]
    batch = pack(rows)
    x = torch.randn(2, 3)
    z, r = net(x, batch)
    for i, row in enumerate(rows):
        s, t = net(x[i : i + 1], pack([row]))
        torch.testing.assert_close(z[6 * i : 6 * i + 6], s, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(r[i : i + 1], t, rtol=1e-5, atol=1e-6)
    kinds = torch.zeros(8, dtype=torch.long)
    values = torch.zeros(8, 14)
    a = losses(net, x, batch, kinds, values, torch.zeros(8, 2))
    b = losses(net, x, batch, kinds, values, torch.ones(8, 2))
    torch.testing.assert_close(a[:4], b[:4], rtol=0, atol=0)
    a[:4].sum().backward()
    assert net.rule[-1].weight.grad is None or not net.rule[-1].weight.grad.any()


def test_rejection_is_in_all_six_denominators():
    from grade_edge_messages import ARMS, METHODS, assess_drawing, tables

    item = {"drawings": {a: {"status": "generation_rejected"} for a in ARMS}}
    results = {}
    for a in ARMS:
        scores, _ = assess_drawing(item, a, None, None, None, None, 0)
        assert set(scores) == set(METHODS)
        for m, s in scores.items():
            assert s["generation_rejected"] == 1
            assert not (s["valid"] or s["verified"] or s["t2"] or s["joint"])
            results[a + "_" + m] = s
    t = tables([{"tags": ["all"], "results": results}])
    assert len(t["scores.csv"]) == 18
    assert all(r["n"] == r["generation_rejected"] == 1 for r in t["scores.csv"])
    assert all(r["tied"] == 1 and r["ppm"] == 0 for r in t["pairs.csv"])
