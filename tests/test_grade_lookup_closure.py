import pytest

from experiments.structure import grade_lookup_closure as study


def test_scope_of_reuse():
    z = dict.fromkeys(study.grade.FIELDS, 0)
    archive = {"predicted": z, "equal": z}
    entries = dict(zip(study.ARMS, ["p", "e", "p", "f"], strict=True))
    calls = []

    def assess(e):
        calls.append(e)
        return z, {"full": True}

    _, proof = study.score(entries, archive, assess, True)
    assert calls == ["p", "e", "f"] and proof["local"] == {"owner": "predicted"}
    with pytest.raises(ValueError, match="drift"):
        study.score(entries, archive, lambda e: ({**z, "verified": 1}, {}), True)


def test_all_guards_bind():
    a = {
        "signed_joint": 2,
        "signed_verified": 3,
        "t1_fail": 4,
        "t2": 5,
        "iou_ppm": 3000,
        "f1_ppm": 3000,
    }
    b = {**a, "signed_joint": 1, "signed_verified": 2, "iou_ppm": 5000, "f1_ppm": 5000}
    assert study.decision(a, b, 2, 1)["pass"]
    assert not study.decision(a, b, 2, 0)["pass"]
    for k, x in zip(a, [1, 2, 5, 4, 2999, 2999], strict=True):
        assert not study.decision({**a, k: x}, b, 2, 1)["pass"]


def test_discordance_ignores_agreements():
    rows = [
        {k: {"t2": v} for k, v in zip(study.ARMS, row, strict=True)}
        for row in [(1, 1, 1, 1), (1, 0, 1, 0), (0, 1, 0, 1), (0, 0, 1, 1)]
    ]
    assert study.discordance(rows, "local") == {
        "arm": "local",
        "wins": 1,
        "preserved": 1,
        "losses": 1,
        "recovered": 0,
    }
    assert study.discordance(rows, "fixed") == {
        "arm": "fixed",
        "wins": 1,
        "preserved": 0,
        "losses": 1,
        "recovered": 1,
    }
