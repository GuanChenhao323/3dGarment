import math

import numpy as np
import pytest
from anonymous_pattern import (
    CLOSE,
    END,
    FREE,
    NEXT,
    OPEN,
    START,
    context,
    decode_rule,
    plan,
    supervision,
)
from edge_program import meta


def specimen():
    names = ["z", "a"]
    links = [[["a", 0], ["z", 0], 1], [["z", 1], ["z", 2], 0]]
    panels = [
        {
            "name": n,
            "verts": [[0, 0], [30, 0], [30, 40], [0, 40]],
            "edges": [
                ["line"],
                ["quad", [1, -2]],
                ["arc", 2],
                ["cubic", [-1, 0], [1, 0]],
            ],
            "place": [0, 0, 0, 0, 0, 0],
        }
        for n in names
    ]
    return {
        "meta": meta(names, links),
        "panels": panels,
        "stitches": links,
        "relations": [["ease", 1, 0.02], ["gather", 0, 1.25]],
    }


def test_reindex_with_self_join_and_flip():
    x = specimen()
    g, tokens, _, _, _, order, codes = supervision(x)
    assert tokens == [OPEN + 3, OPEN, CLOSE, FREE, NEXT, CLOSE, FREE, FREE, FREE, END]
    assert g["stitches"] == [
        [["p000", 1], ["p000", 2], 0],
        [["p001", 0], ["p000", 0], 1],
    ]
    assert [codes[k] for k in order] == x["relations"][::-1]
    assert g["panels"][1]["verts"] == x["panels"][1]["verts"]
    x["relations"] = [0, 0]
    assert supervision(x)[1] == tokens


@pytest.mark.parametrize(
    "tokens",
    [
        [CLOSE],
        [END],
        [OPEN, FREE, FREE, END],
        [OPEN, CLOSE, END],
        [FREE, FREE, FREE, END],
        [OPEN, CLOSE, CLOSE, END],
        [OPEN, CLOSE, FREE, END, FREE],
        [START],
        [OPEN, CLOSE, FREE],
    ],
)
def test_illegal_programs(tokens):
    with pytest.raises(ValueError):
        context(tokens)


def test_non_stack_closing_order():
    _, links, positions = plan([OPEN, OPEN + 1, CLOSE + 1, CLOSE, END])
    assert positions == [0, 1]
    assert links[0][1][1] == 2 and links[1][1][1] == 3
    for cls in range(1, 5):
        s = np.zeros(10)
        s[cls] = 1
        s[cls + 5] = math.log(1.2)
        kind, side, v = decode_rule(s)
        assert side == (cls - 1) % 2 and kind == ("gather" if cls >= 3 else "ease")
        assert v == pytest.approx(1.2 if cls >= 3 else 0.2)


def test_shape_and_target_provenance_are_separate():
    from prepare_anonymous import convert

    o = specimen()
    g = {k: v for k, v in o.items() if k != "relations"}
    geo = convert(g, "geometry")
    program = convert(o, "program")
    np.testing.assert_array_equal(geo[0], program[0])
    np.testing.assert_array_equal(geo[1], program[1])
    assert not np.array_equal(geo[2], program[2])
    with pytest.raises(ValueError):
        convert(o, "geometry")
    with pytest.raises(ValueError):
        convert(g, "program")


def test_action_mask_matches_compiler():
    pytest.importorskip("torch")
    from anonymous_model import legal
    from anonymous_pattern import VOCAB, advance

    for state in ((0, 0, 0, 0), (0, 3, 1, 0), (1, 3, 0, 1), (0, 1, 128, 1)):
        mask = legal(state)
        for t in range(VOCAB):
            if mask[t]:
                advance(state, t)
            else:
                with pytest.raises(ValueError):
                    advance(state, t)


def test_backward_context_excludes_padding_and_forward_plan_is_causal():
    torch = pytest.importorskip("torch")
    from anonymous_model import Anonymous
    from predict_anonymous import trajectory
    from torch.nn.utils.rnn import pad_sequence

    torch.set_num_threads(1)
    net = Anonymous(5).eval()
    image = torch.zeros(1, 5)
    a = trajectory([OPEN, CLOSE, FREE, END])
    b = trajectory([OPEN, CLOSE, FREE, FREE, NEXT, FREE, FREE, FREE, END])
    with torch.no_grad():
        one = net(image, a[None], torch.tensor([len(a)]))
        two = net(
            image.expand(2, -1),
            pad_sequence([a, b], batch_first=True),
            torch.tensor([len(a), len(b)]),
        )
    for x, y in zip(one, two, strict=True):
        torch.testing.assert_close(x[0], y[0, : len(a)])
    torch.testing.assert_close(two[0][0, :4], two[0][1, :4])


def test_no_truncation_repair():
    torch = pytest.importorskip("torch")
    from anonymous_model import Anonymous
    from anonymous_pattern import LIMIT

    net = Anonymous(5).eval()
    with torch.no_grad():
        net.next_event.weight.zero_()
        net.next_event.bias.zero_()
        net.next_event.bias[END] = 10
        net.next_event.bias[FREE] = 5
    assert net.propose(torch.zeros(1, 5), False)[0]["status"] == "illegal"
    r = net.propose(torch.zeros(1, 5), True)[0]
    assert r["status"] == "limit" and r["actions"] == [FREE] * LIMIT


def test_margin_and_orientation():
    pytest.importorskip("torch")
    from reserve_ease_margin import interior, proposal
    from score_stitch_program import parse_output

    from sewable.gen.stitch_program import compact

    assert interior(0.01, 100) == 0
    assert interior(0.1, 0) == 0
    assert (1 + interior(0.09, 130)) * 133 == pytest.approx(1.09 * 130)
    g, *_ = supervision(specimen())
    p, _, _ = parse_output(compact(g), "geometry")
    for side in (0, 1):
        codes = [["ease", side, 0.2], ["gather", 0, 1.2]]
        actual = proposal(g, codes)
        receiving = p.edge(tuple(g["stitches"][0][1 - side])).length()
        assert actual[0] == ["ease", side, interior(0.2, receiving)]
        assert actual[1] == codes[1] and codes[0][2] == 0.2


def test_beam_mask_has_the_same_language():
    torch = pytest.importorskip("torch")
    from anonymous_model import legal
    from anonymous_pattern import MAX_LIVE
    from beam_anonymous import mask

    states = [
        (1, edge, live, done)
        for edge in (0, 2, 3, 7)
        for live in (0, 1, 17, MAX_LIVE)
        for done in (0, 2)
    ]
    a = mask(torch.tensor(states), torch.zeros(len(states), dtype=torch.bool))
    np.testing.assert_array_equal(a.numpy(), np.stack([legal(s) for s in states]))
    finished = mask(torch.tensor(states), torch.ones(len(states), dtype=torch.bool))
    assert finished[:, 0].all() and not finished[:, 1:].any()


def test_beam_coverage_is_separate_from_selection():
    pytest.importorskip("torch")
    from score_anonymous_beam import classify, shape

    simple = [OPEN, CLOSE, FREE, END]
    target = [OPEN, FREE, FREE, CLOSE, FREE, END]
    paths = [{"actions": simple, "logp": -1.0}, {"actions": target, "logp": -1.1}]
    result = classify(paths, shape(target))
    assert (
        not result["sum"]["exact"]
        and result["mean"]["exact"]
        and result["any"]["exact"]
    )
    assert not classify([], shape(target))["sum"]["valid"]
    with pytest.raises(ValueError):
        classify(paths[::-1], shape(target))


def test_padding_never_resurrects_a_dead_beam():
    torch = pytest.importorskip("torch")
    from anonymous_model import Anonymous
    from beam_anonymous import search

    net = Anonymous(5).eval()
    with torch.no_grad():
        net.next_event.weight.zero_()
        net.next_event.bias.zero_()
        net.next_event.bias[OPEN] = 5
        net.next_event.bias[CLOSE] = 6
        net.next_event.bias[END] = 10
    x = torch.zeros(2, 5)
    greedy = net.propose(x, True)
    paths = search(net, x, 1)
    assert all(
        a[0]["actions"] == b["actions"] for a, b in zip(paths, greedy, strict=True)
    )
    for group in search(net, x):
        assert 0 < len(group) <= 8
        for path in group:
            assert path["actions"][-1] == END and min(path["actions"]) >= END
