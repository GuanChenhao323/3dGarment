import pytest
from score_unique_prefix import diversity


def test_sequence_and_graph_counts():
    def block(symbols):
        return {
            "picks": {"mean": 0},
            "beam": [{"actions": [k, 6, 8, 3, 9, 9, 9, 2]} for k in symbols],
        }

    v = diversity(block([7, 5]), block([5, 6]), {})
    assert v["old_paths"] == 2 and v["old_sequences"] == 1
    assert v["same"] == 1 and v["gained"] == 1 and v["lost"] == 0
    with pytest.raises(ValueError):
        diversity(block([7]), block([7, 5]), {})
