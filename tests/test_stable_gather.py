import pytest

from experiments.structure import stable_gather as g


def passed():
    return dict.fromkeys(g.STAGES[1:-1], True)


@pytest.mark.parametrize("field", g.STAGES[1:-1])
def test_all_conditions_are_required(field):
    row = passed()
    row[field] = False
    if field == "role":
        row["amount"] = False
    stage, (_, _, _, strict) = g.metrics(row)
    assert stage == field and not strict


def test_same_target_identity_and_unchanged_flip():
    for key in ("remap", "flip"):
        row = passed()
        row[key] = False
        assert g.metrics(row)[1] == (True, True, False, False)
    assert g.metrics(None) == ("missing", (False, False, False, False))


def test_no_credit_for_disjoint_hits():
    truth = {i: ("gather", None, 1.23, 100) for i in (0, 1)}
    views = {
        "late": {0: {**passed(), "length": False}, 1: {**passed(), "amount": False}},
        "fixed": {},
    }
    scores = {k: {"valid": 1, "t1_fail": 0} for k in views}
    z = g.summarize(truth, views, scores)
    a = z["totals"]["late"]["other"]
    assert a["instruction"] == a["stable"] == 1 and a["strict"] == 0
    assert not z["protected"]["fixed"]["gain"]


def test_harming_plain_seam_or_cutting_vetoes_gain():
    truth = {0: ("gather", None, 1.25, 120), 1: ("seam_equal", None, None, 40)}
    views = {
        "late": {0: passed(), 1: {**passed(), "length": False}},
        "local": {1: passed()},
    }
    scores = {k: {"valid": 1, "t1_fail": 0} for k in views}

    def safe():
        return g.summarize(truth, views, scores)["protected"]["local"]["gain"]

    assert not safe()
    views["late"][1] = passed()
    assert safe()
    scores["late"]["t1_fail"] = 1
    assert not safe()
