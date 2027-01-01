import numpy as np
import torch

from experiments.structure.predict_count_prefix import dec, legal, requests


def test_anonymized_hints_preserve_candidate_order_and_duplicates():
    classes = [
        (2, 1, 1, 0, 0),
        (2, 1, 1, 1, 0),
        (3, 2, 2, 0, 0),
        (4, 3, 3, 1, 1),
        (5, 4, 4, 2, 1),
    ]
    r = requests(
        classes,
        {
            "five": torch.tensor([[1, 2, 0, 3]]),
            "expanded": torch.tensor([[1, 2, 3, 4]]),
        },
        0,
    )
    assert r["hidden"][0] == r["hidden"][2]
    assert r["five"][0] != r["five"][2]
    assert r["empty"] == [()]
    for a, b in [("expanded", "triple"), ("five", "hidden")]:
        assert [u[:3] for u in r[a]] == r[b]


def test_capped_optimization_matches_full_milp():
    search = dec.Search(
        [("a",), ("a", "a")], [[(), (1, 1, 0), (1, 1, 0, 0)], [(), ((0, 1, 0),)]]
    )
    for z in np.random.default_rng(72).normal(size=(10, 5)) * 10:
        plan = legal(search, z)
        joint = search.decode(z)["joint"]
        assert plan["actions"] == joint["actions"]
        assert abs(plan["regret"] - joint["regret"]) < 1e-5
