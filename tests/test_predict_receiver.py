import pytest
import torch
from predict_receiver import ARMS, POLICIES, draw, policies


def test_frozen_types_and_sides():
    before = [0, ["ease", 1, 0.1], ["gather", 0, 2.0], ["gather", 1, 1.8]]
    a = torch.tensor([[0.2, 0.4]] * 4)
    p = policies(before, {"independent": a, "shared": a * 2}, 1.1)
    assert p["equal"] == [0] * 4
    assert p["program_fixed"] == [0, 0, ["gather", 0, 1.1], ["gather", 1, 1.1]]
    for m in ARMS:
        assert p[m][:2] == [0, 0]
        assert [x[:2] for x in p[m][2:]] == [["gather", 0], ["gather", 1]]
    assert p["independent"][3][-1] == p["shared"][2][-1]
    with pytest.raises(ValueError):
        policies(before, {m: a[:3] for m in ARMS}, 1.1)


def test_all_policies_charge_generation_rejection():
    d = {"status": "limit"}
    row = draw(None, None, None, None, d, None, {"direct": {"drawing": d}}, 1.1)
    for arm in ARMS:
        assert row[arm]["solutions"] == {
            k: {"status": "generation_rejected"} for k in POLICIES
        }
