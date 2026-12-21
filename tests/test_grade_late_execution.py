import pytest

from experiments.structure import grade_late_execution as m


def test_changed_commands_keep_both_controls(monkeypatch):
    entry = {
        "status": "ok",
        "geometry": {},
        "solutions": {"equal": "e", "program": "previous"},
    }
    plan = {"operations": [1]}
    plain = {"raw_attached": 0, "equal_verified": 1, "program_joint": 0}
    z, proof = m.grade_one(plain, entry, plan, [1], {"owner": "plain"}, None)
    assert z == plain and proof["owner"] == "plain"
    assert m.project(entry, plan, [0], {"owner": "equal"}) == {
        "equal": "e",
        "program": "e",
    }
    with pytest.raises(ValueError, match="equality"):
        m.project(entry, plan, [0], {"program": "late"})
    monkeypatch.setattr(m.grade.old, "reference", lambda _: ())
    monkeypatch.setattr(m.grade.old, "expected", lambda: None)

    def fake_grade(obj, codes, sol, *args):
        assert sol == {"equal": "e", "program": "late"}
        return {"raw_attached": 1, "equal_verified": 1, "program_joint": 1}, {}

    monkeypatch.setattr(m.grade, "grade", fake_grade)
    args = (entry, plan, [2], {"program": "late"}, None)
    assert m.grade_one(plain, *args)[0]["program_joint"]
    with pytest.raises(ValueError, match="control"):
        m.grade_one({**plain, "equal_verified": 0}, *args)
