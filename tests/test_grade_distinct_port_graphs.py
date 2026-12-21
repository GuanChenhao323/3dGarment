import pytest

from experiments.structure import grade_distinct_port_graphs as m


def test_lost_contours_are_not_offset_by_gains(monkeypatch):
    monkeypatch.setattr(m.g, "TAGS", {"all": 5, "novel": 3})
    result = []
    for i in range(5):
        a = dict.fromkeys(m.METRICS, 0)
        b = a.copy()
        if i < 3:
            b["graph"] = b["positions"] = 1
        else:
            a["graph"] = b["graph"] = a["positions"] = 1
        result.append(
            {
                "novel": i < 3,
                "scores": {
                    k: {"named": a.copy(), "distinct": b.copy()} for k in m.model.ARMS
                },
            }
        )
    gates = m.tables(result)["port_class_gate.csv"]
    assert all(not r["prioritize"] and r["contour_losses"] == 2 for r in gates)
    result[-1]["scores"]["typed"]["distinct"]["positions"] = 1
    assert {
        r["method"]: r["prioritize"] for r in m.tables(result)["port_class_gate.csv"]
    } == {"typed": 1, "plain": 0}
    with pytest.raises(ValueError, match="denominator"):
        m.tables(result[:-1])
