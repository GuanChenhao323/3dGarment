import numpy as np
import torch
from incident_groups import Context
from incident_votes import choose, nearest
from propose_bundle_graphs import Search


def test_cosine_ties_use_training_order():
    assert nearest(
        torch.tensor([[1.0, 1.0], [1.0, 0.0], [2.0, 0.0]]),
        torch.tensor([[3.0, 0.0]]),
        2,
    ).tolist() == [[1, 2]]


def test_joint_vote_counts_shared_choice_per_endpoint():
    s = Search(
        [("a",), ("b",), ("a", "b")],
        [[(), (1, 0, 0), (0, 1, 0)], [(), (1, 0, 0)], [(), ((0, 0, 0),), ((1, 0, 1),)]],
    )
    y = np.array([[1, 4, 6], [2, 4, 7]])
    ctx = Context(s, y, "mask")
    cost = np.zeros(len(s.ind))
    cost[2] = 1.0
    p = choose(ctx, s.ind, np.repeat(y[1:], 3, axis=0), cost)
    assert p["filter"]["picks"] == [1, 1, 1]
    for k, m in [("joint", 2), ("separate", 3)]:
        assert p[k]["picks"] == [2, 1, 2]
        assert np.isclose(p[k]["vote"], m * np.log(4))
    p = choose(ctx, np.array([1, 4, 7]), y, cost)
    assert all(v == {"failure": "infeasible"} for v in p.values())
