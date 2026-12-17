import pytest
import torch
from grade_site_choice import advance
from site_choice import choices


def test_membership_does_not_change_shared_amounts():
    typed = [["gather", 0, 2], 0, ["gather", 1, 1.3], ["ease", 0, 0.02]]
    separate = [0, ["gather", 1, 1.8], ["gather", 0, 2], 0]
    g, v = choices(
        torch.tensor([[100.0, 100.0], [100.0, 180.0], [120.0, 200.0], [102.0, 100.0]]),
        typed,
        separate,
    )
    assert v == [[0, 1, 0], [1, 0, 1]]
    for k in ("nearest", "bisector", "union", "intersection"):
        assert g[k][2:].equal(g["no_ease"][2:])
    assert g["nearest"][0].equal(g["intersection"][0])
    assert g["nearest"][1].equal(g["union"][1])
    assert g["bisector"][0, 0] / g["bisector"][0, 1] == pytest.approx(
        (2 + 2.5**0.5) / (1 + 2.5**0.5)
    )


def test_no_conflict_and_zero_tie():
    g, v = choices(torch.ones((2, 2)), [0, 0], [0, 0])
    assert not v and all(torch.equal(a, g["no_ease"]) for a in g.values())
    _, v = choices(torch.zeros((1, 2)), [0], [["gather", 1, 1.7]])
    assert v == [[0, 0, 0]]


def test_must_beat_both_and_respect_protections():
    base = {"excluded": 90, "cut": 10, "rejected": 0, "clear": 30}
    other = dict(base, excluded=80)
    good = dict(base, excluded=79)
    assert advance(good, base, other)
    for change in ({"excluded": 80}, {"cut": 11}, {"clear": 29}, {"rejected": 1}):
        assert not advance(dict(good, **change), base, other)
