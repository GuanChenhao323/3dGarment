import pytest
import substitute_gather_amount as mod


def test_only_addressed_magnitude():
    a, b, c, d, e, f, g, h = [["x", i] for i in range(8)]
    pred = [
        ["gather", c, d, 1.5],
        ["gather", a, b, 1.2],
        ["seam_equal", e, f],
        ["gather", g, h, 1.2],
    ]
    truth = [["gather", e, f, 1.3], ["gather", a, b, 1.4], ["gather", d, c, 1.2]]
    ops, n = mod.substitute(pred, truth)
    assert (
        n == 1
        and pred[1][3] == 1.2
        and ops == [["gather", a, b, 1.4], pred[0], pred[2], pred[3]]
    )
    assert mod.partition(ops, truth) == [pred[2], ops[0], pred[0]]
    for v, w in ((pred[:-3], truth), (pred + pred, truth), (pred, truth + truth)):
        with pytest.raises(ValueError):
            mod.substitute(v, w)


def test_denominators(monkeypatch):
    monkeypatch.setattr(mod, "interval", lambda v: [(int(v.sum()), 0, 0)])
    d = {"rank": 1, "status": "limit"}
    old = {"rank": 1, "unseen": 1, "labels": []}
    old.update(
        {
            m: {"generation_rejected": 1, "verified": 0, "exact_verified": 0}
            for m in mod.HEADS
        }
    )
    a = mod.example(d, d, d, old, None)
    b = dict(a, rank=2, rejected=0, unseen=0)
    for m in mod.HEADS:
        b[m] = dict(
            a[m],
            verified=1,
            changed=3,
            seams=[
                ("other", "correct", 1, 0, 0),
                ("other", "blocked", 1, 1, 0),
                ("mode", "correct", 0, 1, 1),
            ],
        )
    t, s = mod.summarize([a, b])
    assert len(t) == 6 and len(s) == 10
    assert t[0]["n"] == 2 and t[0]["higher"] == 1 and t[0]["rejected"] == 1
    assert s[1]["harmed"] == 1 and s[1]["closure"] == 1
    assert s[2]["matched"] == 2 and s[3]["matched"] == 1 and s[3]["fixed"] == 1
