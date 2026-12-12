import pytest

torch = pytest.importorskip("torch")
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from train_pair_readout import Relation
from train_stitch_vertex import (
    MODES,
    RULES,
    WIDTH,
    Vertex,
    combine,
    directed,
    endpoint,
    features,
    links,
)


@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("flip", [0, 1])
def test_endpoints_and_ordered_roles(side, flip):
    tokens = [FREE, OPEN + 2 * side + flip, FREE, NEXT, FREE, FREE, CLOSE, END]
    idx, nxt, prev, mate, flags, mask = links(tokens)
    assert idx.tolist() == [[6, 1, 1] if side else [1, 6, 1]]
    assert nxt.tolist() == [1, 2, 0, 3, 5, 6, 4, 7]
    assert prev[nxt].tolist() == list(range(8))
    assert endpoint(nxt, mate, flags, False)[1].item() == (4 if flip else 6)
    assert endpoint(nxt, mate, flags, True)[6].item() == (1 if flip else 2)
    v = directed(torch.arange(10.0).reshape(1, 10), idx, 8)
    assert v[1].tolist() == v[6, [0, 2, 1, 4, 3, 6, 5]].tolist()
    assert not v[0].any()
    assert mask.sum() == 6


def test_local_and_paired_exclude_disallowed_inputs():
    tokens = [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END]
    heads = {m: Relation() for m in RULES}
    v = torch.randn(8, 14)
    (base, sides), _, mask = features(
        torch.randn(8, 96), torch.randn(8, 4), v, tokens, heads
    )
    modified = sides.clone()
    modified[:, :, 22:] += 1
    for m in MODES:
        x = combine(base, sides, m)
        assert x.shape == (6, WIDTH)
        assert torch.equal(Vertex()(x), v[mask, :2])
        assert torch.equal(x, combine(base, modified, m)) == (m not in RULES)
    modified[:, :, 11:22] += 1
    assert torch.equal(combine(base, sides, "local"), combine(base, modified, "local"))
    assert not torch.equal(
        combine(base, sides, "paired"), combine(base, modified, "paired")
    )
    assert not sides[2, :, 11:].any()
