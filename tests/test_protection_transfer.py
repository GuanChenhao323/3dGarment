import pytest

from experiments.structure import protection_transfer as m


def test_bridge_rejections(monkeypatch):
    monkeypatch.setattr(m, "check", lambda *_: None)
    d = {"invalid": "empty"}
    assert m.apply("", d, {"status": "generation_rejected"}) is None
    with pytest.raises(ValueError):
        m.apply("", d, {"status": "complete"})
    with pytest.raises(ValueError):
        m.apply("", {}, {"status": "generation_rejected"})


def test_wrong_row(monkeypatch):
    from pathlib import Path

    monkeypatch.setattr(m, "locked", lambda *_: {"rank": 2, "protocol": "a"})
    with pytest.raises(ValueError):
        m.response(Path("."), {"files": {"case_001.json": "x"}, "protocol": "a"}, 1)
