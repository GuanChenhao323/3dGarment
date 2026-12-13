"""An incoming seam must preserve its pointer order and flip at a splice."""

from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from audit_panel_splices import chain, index, join, parse, rebuild


def path(a, b, flip=0, full=True):
    t = [OPEN + flip] + [FREE] * a + [NEXT, CLOSE] + [FREE] * b + [END]
    return parse(t, full)


def test_join():
    target = path(2, 3)
    src = [path(2, 2), path(3, 3)]
    db = index(src)
    z = chain(target, db)
    assert len(z) == 2 and z == join(target, db, db)
    rebuild(target, z, [src, src])
    assert len(chain(target, index([*src, target]))) == 1
    assert not chain(target, index([src[0], path(3, 3, 1)]))
    assert path(2, 2, full=False) == path(3, 3, full=False)


def test_multiblock():
    def sequence(a, b, c):
        return parse(
            [OPEN]
            + [FREE] * a
            + [NEXT, CLOSE, OPEN]
            + [FREE] * b
            + [NEXT, CLOSE]
            + [FREE] * c
            + [END],
            True,
        )

    t = sequence(2, 2, 2)
    s = [sequence(2, 3, 3), sequence(3, 2, 3), sequence(3, 3, 2)]
    db = index(s)
    z = chain(t, db)
    assert len(z) == 3
    assert not join(t, db, db)
    rebuild(t, z, [s] * 3)


def test_pointer_order():
    t = parse(
        [
            OPEN + 1,
            OPEN,
            OPEN + 1,
            NEXT,
            CLOSE + 1,
            CLOSE,
            FREE,
            NEXT,
            CLOSE,
            FREE,
            FREE,
            END,
        ],
        True,
    )
    assert t[1] == ((), (1, 0, 1), (1,), ())


def test_scoring():
    import torch
    from predict_anonymous import trajectory
    from predict_panel_splices import logscore
    from train_serial_plain import Plain

    torch.manual_seed(1212)
    net = Plain(32).eval()
    im = torch.randn(1, 32)
    seqs = [
        [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END],
        [FREE, OPEN, FREE, CLOSE, END],
    ]
    with torch.no_grad():
        scores = logscore(net, im, seqs)
        for s, v in zip(seqs, scores, strict=True):
            logits = net(im, trajectory(s)[None], torch.tensor([len(s)]))[0][0]
            expected = logits.log_softmax(-1)[torch.arange(len(s)), s].mean()
            torch.testing.assert_close(expected, torch.tensor(v))


def test_novelty():
    from predict_panel_splices import combinations
    from probe_opening_bits import canonical
    from score_panel_splices import support

    train = [
        [OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END],
        [OPEN, FREE, FREE, FREE, NEXT, CLOSE, FREE, FREE, FREE, END],
    ]
    keys = {tuple(canonical(s)) for s in train}
    got = combinations([0, 1], train, keys, [0.9, 0.8])
    assert len(got) == 2
    for r in got:
        assert tuple(canonical(r["actions"])) not in keys
        assert support(r["actions"], [0, 1], train) == [1, 1, 1]
