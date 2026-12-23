import pytest

from experiments.structure import shadow_contour_support as s


def test_partition_and_gain():
    keys = [(0, 0), (0, 1), (1, 2)]
    ids = [0, 2]
    chosen = {"old": 2, "local": 0}
    for k, t in [
        ("no_graph", (2, 5)),
        ("wrong_boundary", (0, 4)),
        ("discarded", (0, 1)),
        ("choice", (1, 2)),
        ("hit", (0, 0)),
    ]:
        r = s.classify(keys, t, ids, chosen)
        assert r[k] == 1
        if k == "discarded":
            assert r["gain_graph"] == 1 and not r["gain_exact"]
        if k == "choice":
            assert r["loss_graph"] == r["loss_exact"] == 1
    for invalid in ([0], [0, 1, 2], [1, 2]):
        with pytest.raises(ValueError):
            s.classify(keys, (0, 0), invalid, chosen)
