import audit_protected_baselines as a
import pytest


def test_paired_structure(monkeypatch):
    monkeypatch.setattr(a, "interval", lambda z: [(0, 0, 0)] * z.shape[1])
    zero = dict.fromkeys(a.FIELDS, 0)
    rows = [
        {"cluster": k, "raw": zero, "posterior": dict(zero, t2=1)} for k in [1, 1, 1, 2]
    ]
    r = a.paired(rows, "posterior", "raw", "total")[0]
    assert r["higher"] == 4 and r["positive"] == 2 and r["without_largest"] == 1
    assert r["cluster_p_ppm"] == 500000 and r["p_ppm"] == 125000


def test_integrity():
    v = {
        "valid": 1,
        "matched": 3,
        "complete": 1,
        "t2": 1,
        "stable_cut": 1,
        "exact": 1,
        "generation_rejected": 0,
        "over": 0,
    }
    raw = {"rank": 1, "unseen": 0, "plain": {"raw": v}}
    s = dict(
        rank=1,
        unseen=0,
        **{
            k: dict(v, verified=1, exact_verified=1, fixed=0, harmed=0)
            for k in a.ARMS[1:]
        },
    )
    assert a.combine(raw, s, 1)["raw"]["verified"] == 1
    s["median"]["over"] = 1
    with pytest.raises(ValueError):
        a.combine(raw, s, 1)
