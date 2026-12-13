import pytest
from grade_prefix_beam import score, transitions


def test_new_exact_graph_only_counts_own_verification():
    def row(a, b, c, d):
        return {
            "exact": {"mean": a, "prefix": b},
            "scores": {
                "mean": {"raw": {"complete": a}, "k": {"verified": c}},
                "prefix": {"raw": {"complete": b}, "k": {"verified": d}},
            },
        }

    result = transitions(
        [row(1, 0, 0, 1), row(1, 0, 1, 0), row(0, 1, 1, 0), row(1, 1, 1, 1)],
        "mean",
        "k",
    )
    assert result == {
        "gain": 2,
        "gain_complete": 2,
        "gain_verify": 1,
        "loss": 1,
        "loss_complete": 1,
        "loss_verify": 0,
    }


def test_stale_alias_rejected():
    from grade_prefix_beam import RULES

    old = {"checks": {"independent": {key: {} for key in ("raw", *RULES)}}}
    with pytest.raises(ValueError, match="Reused"):
        score(
            None,
            {"entries": {}, "use": {"mean": "prefix"}},
            old,
            {"mean": 1, "prefix": 0},
        )
