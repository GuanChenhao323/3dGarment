import pytest
from replay_vertex_t2 import POLICIES, measure, replay


@pytest.mark.parametrize(
    ("matched", "cut", "over", "stable", "key"),
    [
        (0, 0, 0, 0, "gate_loss"),
        (1, 0, 0, 0, "partial"),
        (2, 1, 1, 0, "cut_failure"),
        (2, 0, 1, 0, "directed_loss"),
        (2, 0, 0, 0, "rematch_loss"),
        (2, 0, 0, 1, "verified"),
    ],
)
def test_native_breakdown(matched, cut, over, stable, key):
    row = measure(0, 1, matched, 2, 2, cut, over, stable, 876500, 312500)
    assert row[key] == 1 and row["transfer_only"] == 1
    assert (
        sum(
            row[k]
            for k in (
                "gate_loss",
                "partial",
                "cut_failure",
                "directed_loss",
                "rematch_loss",
                "verified",
            )
        )
        == 1
    )


def test_model_only_success():
    row = measure(1, 0, 2, 2, 2, 0, 1, 0, 0, 0)
    assert row["native_only"] and not row["verified"]
    with pytest.raises(ValueError, match="stable"):
        measure(1, 1, 2, 2, 2, 0, 1, 1, 0, 0)


def test_generation_failure_retained():
    failed = {"valid": 0}
    out = replay(
        {"status": "limit"}, None, None, failed, {k: failed for k in POLICIES}, None, 3
    )
    assert tuple(out) == POLICIES and all(not any(r.values()) for r in out.values())
