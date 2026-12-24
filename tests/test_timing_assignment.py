import pytest

from experiments.structure.timing_assignment import EPS, classify, panel_map


def test_separate_overlapping_cost_conflicts():
    assert classify({"limited": 1}) == "limited"
    for x, y, label in [
        (0, 0, "tied"),
        (0, 1, "edge"),
        (1, 0, "panel"),
        (1, 1, "both"),
    ]:
        assert (
            classify({"limited": 0, "panel_gap": x + EPS, "edge_gap": y + EPS}) == label
        )


def test_legal_panel_table_retains_unique_pairs():
    t = [(("a", 0), ("x", 1)), (("a", 1), ("x", 0))]
    assert panel_map(t) == {"a": "x"}
    with pytest.raises(ValueError):
        panel_map(t + [(("b", 0), ("x", 2))])
    with pytest.raises(ValueError):
        panel_map(t + [(("a", 2), ("y", 0))])
