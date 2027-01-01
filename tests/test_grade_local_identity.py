import pytest

from experiments.structure import grade_local_identity as g


def test_rejected_and_mismatched():
    assert g.assess(None, None, None, {"invalid": True}, None, None, None, None) is None
    with pytest.raises(ValueError):
        g.assess(None, None, None, {}, None, None, None, None)


def test_keep_untriggered():
    d = {k: {"alerts": [], "own": 1} for k in g.READERS}
    base = {k: {"least": [1] * len(g.FIELDS)} for k in g.READERS}
    result = g.assess(d, base, None, {}, None, None, None, None)
    for k in g.READERS:
        assert result[k]["local"] == result[k]["whole"] == base[k]["least"]
        assert result[k]["trigger"] == 0


def test_include_failures_in_paired_means():
    def vec(f1):
        return [f1 if k == "f1" else 0 for k in g.FIELDS]

    result = {
        k: {
            "least": vec(0.25),
            "whole": vec(0.125),
            "local": vec(0.5),
            "trigger": 1,
            "partial": 1,
            "steps": 3,
            "fallback": "",
        }
        for k in g.READERS
    }
    rows = [{"group": i % 4, "result": result if i >= 32 else None} for i in range(500)]
    tables = g.tables(rows)
    s = tables["local_identity_scores.csv"][2]
    assert s["f1_ppm"] == 468000
    assert s["changed"] == s["partial"] == 468
    p = next(x for x in tables["local_identity_pairs.csv"] if x["metric"] == "f1")
    assert p["delta_ppm"] == p["lo_ppm"] == p["hi_ppm"] == 234000
    assert p["down"] == 0 and p["up"] == 468
