import pytest

from experiments.structure.ordinal_ties import choose


def test_cost_only():
    def p(v):
        return {"actions": [1], "regret": v}

    assert choose(p(1), p(1.000009)) == {
        "tied": "height",
        "best": "height",
        "status": "equal",
    }
    assert choose(p(1), p(2)) == {"tied": "rank", "best": "height", "status": "height"}
    assert choose(p(2), p(1)) == {"tied": "rank", "best": "rank", "status": "rank"}
    assert choose(p(1), {"failure": "timeout"})["tied"] == "height"
    with pytest.raises(ValueError):
        choose(p(0), p(float("nan")))
