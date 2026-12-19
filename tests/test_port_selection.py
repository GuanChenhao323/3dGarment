import numpy as np
from predict_port_rank import select


def test_selector_cannot_reorder_or_use_an_outside_candidate():
    r = {"plans": [{"picks": [j]} for j in range(4)], "menus": {"sum": [0, 2, 1]}}
    out = select(
        r,
        np.array([0]),
        np.arange(4),
        {"tie": np.array([0, 0, 0, 5]), "win": np.array([0, 1, 2, 3])},
    )
    assert out["tie"]["choice"] == 0
    assert out["win"] == {"choice": 2, "relative": [0.0, 2.0, 1.0]}
