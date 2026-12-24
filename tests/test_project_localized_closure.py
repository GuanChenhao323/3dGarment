import pytest

from experiments.structure import project_localized_closure as study


def test_policies():
    p = study.policies([0, 3, 2])
    assert p["shift"] == [3, 2, 0]
    assert p["predicted"] == p["late"] == [0, 3, 2]
    assert p["equal"] == p["late_equal"] == [0, 0, 0]


def test_reuse_requires_same_shape_and_rule(monkeypatch):
    calls = []

    def run(d, r):
        calls.append((d, r))
        return {"result": d + r}

    monkeypatch.setattr(study, "solve", run)
    inputs = {"a": ([1], [2]), "b": ([1], [3]), "c": ([2], [2]), "d": ([1], [3])}
    saved = {"old": study.entry([1], [2], {"result": [1, 2]})}
    result, receipt = study.fill(inputs, saved)
    assert len(calls) == 2 and set(receipt["new"]) == {"b", "c"}
    assert receipt["owners"] == {"a": "archive_old", "b": "b", "c": "c", "d": "b"}
    assert study.fill(inputs, saved, receipt=receipt)[0] == result and len(calls) == 2
    study.fill(inputs, saved, True)
    assert len(calls) == 5
    receipt["owners"]["a"] = "b"
    with pytest.raises(ValueError, match="provenance"):
        study.fill(inputs, saved, receipt=receipt)


def test_rejected_drawing():
    assert study.solve({"status": "bad"}, [])["status"] == "generation_rejected"
