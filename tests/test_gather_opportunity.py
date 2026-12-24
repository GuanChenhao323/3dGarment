import pytest

from experiments.structure import gather_opportunity as x


@pytest.mark.parametrize(
    ("stats", "n", "want"),
    [
        ((2, 2, 2), 3, "site"),
        ((1, 1, 1), 2, "site"),
        ((2, 1, 1), 2, "side"),
        ((2, 2, 1), 2, "amount"),
        ((2, 2, 2), 2, "within"),
    ],
)
def test_first_mismatch(stats, n, want):
    k, d, a = stats
    assert (
        x.mismatch({"gather": {"target": 2, "kind": k, "side": d, "three": a}}, n)
        == want
    )


def test_unsigned_and_spurious_gain():
    r = {"gain": 1, "loss": 0, "required": 0}
    assert x.classify(r) == ["all", "gain", "no_gather"]
    r.update(gain=0, required=1, complete=1, signed=0)
    assert "unsigned" in x.classify(r) and "opportunity" not in x.classify(r)


def test_no_credit_for_declared_only():
    r = {
        "gain": 0,
        "loss": 0,
        "required": 1,
        "complete": 1,
        "signed": 1,
        "equal": 0,
        "late": 0,
        "gather": 0,
        "declared": 1,
        "proof": {"gather": {"defect": "length"}},
    }
    names = x.classify(r)
    assert "miss" in names and "ease_gain" in names and "fail_length" in names
    assert "rescued" not in names


def test_rescue_within_tolerance():
    r = {
        "gain": 0,
        "loss": 0,
        "required": 1,
        "complete": 1,
        "signed": 1,
        "equal": 0,
        "late": 0,
        "gather": 1,
        "declared": 0,
        "mismatch": "within",
    }
    names = x.classify(r)
    assert "rescued" in names and "miss_within" in names and "ease_loss" in names
