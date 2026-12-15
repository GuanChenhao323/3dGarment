import pytest
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from draw_auxiliary_messages import redraw, response
from draw_edge_messages import generate
from grade_auxiliary_messages import assess_entry
from train_auxiliary_messages import Auxiliary
from train_edge_messages import Drawing, graph, losses, pack


def setup_models(flag):
    torch.manual_seed(708)
    original = Drawing(4, 2).eval()
    aux = Auxiliary(4, 2).eval()
    with torch.no_grad():
        original.rule[-1].weight.zero_()
        original.rule[-1].bias.zero_()
        original.rule[-1].bias[flag] = 10.0
        original.rule[-1].bias[5 + flag] = 0.2
    aux.load_state_dict(original.state_dict())
    return original, aux


def example():
    return (
        torch.randn(1, 4),
        [OPEN + 2, FREE, FREE, NEXT, FREE, CLOSE, FREE, END],
        ["a", "b"],
        {"a": 0, "b": 1},
    )


def test_same_loss_labels_and_rule_gradients_with_constant_message():
    net, aux = setup_models(3)
    x, *parts = example()
    batch = pack([graph(*parts)])
    shape, scores = net(x, batch, True)
    aux_shape, aux_scores = aux(x, batch)
    assert torch.equal(aux_shape, shape)
    assert torch.equal(aux_scores, scores)
    assert not torch.equal(aux_shape, net(x, batch)[0])
    y = torch.zeros(8, 2)
    loss = losses(
        aux, x, batch, torch.zeros(8, dtype=torch.long), torch.zeros(8, 14), y
    )
    loss.sum().backward()
    assert aux.rule[-1].weight.grad.abs().sum() > 0
    assert aux.read.weight.grad[:, 1:].abs().sum() == 0


@pytest.mark.parametrize("role", [0, 1, 2, 3, 4])
@torch.no_grad()
def test_replay_preserves_roles_and_stitch_order(role):
    net, aux = setup_models(role)
    x, *parts = example()
    drawings, rules = generate(
        113, x, {"plain": net, "measured": aux, "program": net}, *parts, [0]
    )
    old = {"drawings": drawings, "codes": rules}
    d, c = redraw(113, x, net, aux, *parts, old)
    assert c["auxiliary"] == c["program"] == rules["program"]
    assert d["auxiliary"] == d["muted"] == drawings["plain"]
    assert (d["muted"] == drawings["program"]) == (role == 0)
    v = response(old, d, c)
    assert (
        v["muted"][0][0]
        == v["program"][0][0]
        == ("seam_equal", "ease", "ease", "gather", "gather")[role]
    )
    old["codes"]["program"] = []
    with pytest.raises(ValueError, match="Procedural replay changed"):
        redraw(113, x, net, aux, *parts, old)


def test_rejected_ablations_remain_in_all_policies():
    r = {"drawings": {"muted": {"status": "generation_rejected"}}}
    results, _ = assess_entry(r, "muted", None, None, None, 0)
    assert set(results) == {"raw", "equal", "program", "auxiliary", "declared"}
    assert all(
        v["generation_rejected"] == 1 and not v["verified"] for v in results.values()
    )
