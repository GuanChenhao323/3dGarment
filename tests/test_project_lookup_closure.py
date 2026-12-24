import pytest

from experiments.structure import project_lookup_closure as study


def fixture():
    saved = {"predicted": {"drawing": "p", "rules": [0]}, "equal": {"drawing": "p"}}
    draws = {
        "input": ["plan", 2, 1, 5],
        "same": {"local": 0, "fixed": 1},
        "drawings": {"local": "l", "fixed": "p"},
    }
    cmds = {
        "input": ["plan", 2],
        "rules": {"late": [0], "equal10": [0], "local": [1], "fixed": [0]},
    }
    return saved, draws, cmds, list(range(6)), "plan"


def test_positions_and_partners():
    args = fixture()
    assert study.inputs(*args) == {"local": ("l", [1]), "fixed": ("p", [0])}
    args[1]["drawings"]["fixed"] = "other"
    with pytest.raises(ValueError, match="drift"):
        study.inputs(*args)
    args[1]["input"][2] = 2
    with pytest.raises(ValueError, match="Unpaired"):
        study.inputs(*args)


def test_resume(monkeypatch):
    monkeypatch.setattr(
        study.old, "read", lambda p: {"source": "code", "rank": 3, "input": ["one"]}
    )
    assert study.resume(study.SPEC, "code", 3, ["one"], True)["rank"] == 3
    with pytest.raises(ValueError, match="Stale"):
        study.resume(study.SPEC, "code", 3, ["two"], True)
