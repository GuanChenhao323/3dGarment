from pathlib import Path

import pytest


def test_vote_paths(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from experiments.structure.audit_contact_votes import PATHS, diagnose, event, tally

    t = [3, 4, 2]
    u = [3, 4, 3]
    assert tally([u, t], t, 3) == ((3, 4, 3), 1, 1)
    assert tally([u, t], t, 2) == ((3, 4), 2, 2)
    for i in range(4):
        flags = [True, True, True, False]
        flags[i] = not flags[i]
        assert diagnose(*flags, "keep", False) == PATHS[i]
    assert diagnose(True, True, True, False, "node_limit", False) == "failed"
    assert diagnose(True, True, True, False, "decline", False) == "declined"
    info = {"mode": u, "high": 2, "low": 1, "status": "accept", "final": u}
    for hit in (0, 1):
        v = event([t, u, u], t, info, 3, u, {tuple(u)}, 0, hit)
        assert v["fixed"] and v["recovered"] == hit and sum(v[k] for k in PATHS) == 1
    row = event([t, u, u], t, info, 3, t, {tuple(t)}, 1, 0)
    assert row["broken"] and row["loss"] and not sum(row[k] for k in PATHS)
    with pytest.raises(ValueError):
        event([t, u, u], t, info, 3, t, {tuple(t)}, 1, 1)
