import pytest
from grade_contact_tables import kind, reason, substitute


def test_replace_only_matches_and_keep_donor_direction():
    a, b, c, d = (["p", i] for i in range(4))
    untouched = ["gather", c, d, 1.6]
    pred = [["seam_equal", a, b], untouched]
    truth = [["ease", b, a, 1.04]]
    assert substitute(pred, truth) == [truth[0], untouched]
    assert pred[0][0] == "seam_equal"
    with pytest.raises(ValueError):
        substitute(pred, truth * 2)
    with pytest.raises(ValueError):
        substitute(pred, [["seam_equal", a, c]])


def test_residual_takes_priority_over_cut_and_rematching():
    v = dict.fromkeys(
        ("valid", "complete", "directed", "cut_directed", "stable_cut", "verified"), 1
    )
    assert reason(v) == "pass"
    v.update(directed=0, cut_directed=0, stable_cut=0, verified=0)
    assert reason(v) == "residual"
    v.update(complete=0)
    assert reason(v) == "incomplete"
    assert [kind(["gather", 0, 1, x]) for x in (1.1, 1.4)] == ["modal", "other_gather"]
