import pytest
import torch
from grade_contact_images import metrics
from propose_contact_images import ranking


def test_duplicate_types_and_absent_contacts():
    a = list(range(64))
    assert metrics(a, {1: 2, 4: 1, -1: 3}, 8) == {
        "hit": 1,
        "unique": 2,
        "instances": 3,
        "all_types": 0,
    }
    assert metrics(a, {1: 2, 4: 1}, 8)["all_types"] == 1
    assert not metrics(a, {}, 8)["hit"]
    with pytest.raises(ValueError):
        metrics([0] * 64, {0: 1}, 8)


def test_stable_order_uses_training_counts():
    score = torch.zeros(1, 66)
    pop = torch.ones(66)
    pop[45] = 10
    score[0, 33] = 1
    assert ranking(score, pop)[0, :4].tolist() == [33, 45, 0, 1]
