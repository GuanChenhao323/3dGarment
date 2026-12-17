import numpy as np
import pytest
from apply_amount_selector import apply, index


def test_stitch_order_and_roles_survive_choice():
    base = [["gather", 1, 1.5], 0, ["ease", 0, 0.05]]
    bank = [
        {
            "h": 4,
            "pos": 0,
            "types": [1, 6],
            "hits": [4, 3, 9],
            "middle": 1,
            "values": [0.01, 0.05, 0.1],
        },
        {
            "h": 4,
            "pos": 1,
            "types": [1, 6],
            "hits": [4, 4],
            "middle": 0,
            "values": [1.5, 1.7],
        },
    ]
    k = index(bank)
    fields = {0: k[4, (1, 6), 1], 2: k[4, (1, 6), 0]}
    v, detail = apply(
        base, fields, bank, {"image": np.array([3, 1, 0, 1, 2]), "shuffle": np.zeros(5)}
    )
    assert v["shuffle"] == base
    assert v["image"] == [["gather", 1, 1.7], 0, ["ease", 0, 0.01]]
    assert v["frequency"] == [["gather", 1, 1.5], 0, ["ease", 0, 0.1]]
    assert detail["0"]["field"] == 1
    with pytest.raises(ValueError):
        apply(base, {0: fields[2]}, bank, {})
    with pytest.raises(ValueError):
        index(bank + bank)
