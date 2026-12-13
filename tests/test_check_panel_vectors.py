from check_panel_vectors import ARMS, COMPARISONS, EXTRA, bounds


def test_known_inputs():
    assert set(ARMS) == {m for a in COMPARISONS for m in a}
    assert bounds({"status": "limit"}, []) == dict.fromkeys(EXTRA, 0)


def test_numpy_predicates_are_archivable(monkeypatch):
    import json

    import check_panel_vectors as checks
    import numpy as np

    monkeypatch.setattr(checks, "parse_output", lambda *_: (None,))
    monkeypatch.setattr(checks, "straight", lambda *_: {0: (), 1: ()})
    monkeypatch.setattr(checks, "blocked", lambda r: np.bool_(r == 10))
    monkeypatch.setattr(checks, "failures", lambda _: [])
    row = bounds({"status": "ok", "geometry": {}}, [])
    assert json.loads(json.dumps(row)) == row
    assert row["pairs10"] == 2 and row["pairs20"] == 0
