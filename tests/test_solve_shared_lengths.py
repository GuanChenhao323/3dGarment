import pytest
import solve_shared_lengths as s


def test_keep_failures():
    c = {"rank": 1, "unseen": 1, "legal": {"program": {"raw": {"valid": 0}}}}
    d = {"rank": 1, "status": "limit"}
    row = s.solve(1, d, d, c)
    assert all(
        r["generation_rejected"] == r["n"] == 1 and not r["valid"]
        for r in s.summarize([row])
    )
    with pytest.raises(ValueError):
        s.summarize([row, row])
    row["equal"]["generation_rejected"] = 0
    with pytest.raises(ValueError):
        s.summarize([row])


def test_solver_error(monkeypatch):
    def error(*args):
        raise RuntimeError("test")

    monkeypatch.setattr(s, "decode", error)
    assert s.attempt(None, None)["status"] == "relation_rejected"
    assert s.attempt(None, [])["status"] == "solver_failed"
