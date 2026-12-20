import pytest

from experiments.structure.develop_sewn import choices, passes


def test_no_independent_reselection():
    scores = [{"named": a, "ordinal": b} for a, b in [(0, 0), (4, 2), (2, 4), (1, 1)]]
    p = choices(scores, 1)
    assert p["first"] == scores[0] and p["procedure"] == scores[1]
    assert p["any"] == {"named": 4, "ordinal": 4}
    scores[0]["named"] = 1
    with pytest.raises(ValueError):
        choices(scores, 1)


def test_transfer_gate():
    rows = [
        {
            "support": s,
            "pick": "first",
            "method": m,
            "full": 4 + 3 * int(m == "ordinal" and s == "all"),
            "role": 8,
        }
        for s in ("all", "unseen", "novel")
        for m in ("named", "ordinal")
    ]
    assert passes(rows)
    for i, k in [(1, "full"), (1, "role"), (3, "full"), (5, "full")]:
        rows[i][k] -= 1
        assert not passes(rows)
        rows[i][k] += 1
