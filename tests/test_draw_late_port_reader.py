import pytest

from experiments.structure import draw_late_port_reader as m


def test_reuse_is_exact(monkeypatch):
    entry = {"status": "ok", "geometry": {"panels": []}}
    plan = {"operations": [["gather", 0, 1.2]], "stitches": [1]}
    assert m.execute(entry, plan, plan["operations"]) == {"owner": "plain"}
    assert m.execute(entry, plan, [0]) == {"owner": "equal"}
    assert m.execute({"status": "rejected"}, plan, [0]) == {"owner": "plain"}
    with pytest.raises(ValueError, match="layout"):
        m.execute(entry, plan, [])

    def solve(d, codes):
        assert d == entry
        return {"solutions": codes}

    monkeypatch.setattr(m.model.project, "solve", solve)
    op = [["gather", 0, 1.3]]
    assert m.execute(entry, plan, op) == {"program": op}
