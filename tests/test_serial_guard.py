from collections import Counter

import pytest
import score_serial_guard as g


def test_failed_graph_counts(monkeypatch):
    monkeypatch.setattr(g, "interval", lambda a: [(0, 0, 0)] * a.shape[1])
    src = {"rank": 1, "status": "generation_rejected"}
    record = {
        "rank": 1,
        "unseen": 1,
        "legal": {"program": {m: {"valid": 0} for m in g.METHODS}},
    }
    r = g.row_for(1, src, src, record, None)
    table, effects = g.summarize([r])
    assert len(table) == 12 and len(effects) == 198
    assert all(t["valid"] == 0 and t["n"] == 1 and t["cd_um"] == "" for t in table)
    with pytest.raises(ValueError):
        g.row_for(2, src, src, record, None)


def test_shared_direction(monkeypatch):
    marker = object()
    calls = []
    monkeypatch.setattr(g, "endpoint_step", lambda p, ops: marker)

    def guarded(p, ops, split, step, initial):
        assert step is marker
        calls.append(split)
        return p, []

    monkeypatch.setattr(g, "guarded", guarded)
    g.choices(None, [], Counter())
    assert calls == [False, True]
