import pytest
import score_shared_lengths as s


def test_failure_accounting(monkeypatch):
    monkeypatch.setattr(s, "interval", lambda mat: [(0, 0, 0)] * mat.shape[1])
    row = {**dict.fromkeys(s.FIELDS, 0), "generation_rejected": 1}
    data = {m: row.copy() for m in s.MODES}
    ctrl = {"rank": 1, "unseen": 1, "legal": {"program": data}}
    case = {"rank": 1, "unseen": 1, **data}
    r = s.replay(1, {"rank": 1, "status": "limit"}, ctrl, case, None)
    totals, effects = s.summarize([r])
    assert len(totals) == 16 and len(effects) == 140
    assert all(
        t["generation_rejected"] == t["n"] == 1 and t["cd_um"] == "" for t in totals
    )
    assert all(t["tied"] == 1 for t in effects)
    r["shared"]["equal"]["generation_rejected"] = 0
    with pytest.raises(ValueError):
        s.summarize([r])
