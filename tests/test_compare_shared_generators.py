import pytest
from compare_shared_generators import EXTRA, FIELDS, FIXED, validate_row


def test_success_requires_both_replays():
    raw = dict.fromkeys(FIXED, 0)
    raw.update(valid=1, complete=1, directed=1, exact=1, cut_directed=1, t1_fail=0)
    gate = dict.fromkeys(FIELDS, 0)
    gate.update(
        cut_directed=1,
        stable_cut=1,
        verified=1,
        exact_verified=1,
        non_equal=1,
        gather=1,
    )
    replay = {**raw, **gate, **dict.fromkeys(EXTRA, 0), "t2": 1, "strict": 1}
    assert validate_row(raw, gate, replay)["verified"] == 1
    for k in ("verified", "strict", "t2", "stable_cut", "complete", "over"):
        with pytest.raises(ValueError):
            validate_row(raw, gate, {**replay, k: 1 - replay[k]})
    with pytest.raises(ValueError):
        validate_row(raw, dict(gate, plain=1))


def test_all_failures_counted():
    raw = dict.fromkeys(FIXED, 0)
    raw.update(t1_fail=0, cut_directed=0)
    gate = dict.fromkeys(FIELDS, 0)
    with pytest.raises(ValueError):
        validate_row(raw, gate)
    raw["generation_rejected"] = 1
    assert validate_row(raw, gate)["generation_rejected"] == 1
