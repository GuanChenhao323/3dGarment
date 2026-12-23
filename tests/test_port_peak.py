import pytest

from experiments.structure import port_peak as z


def test_reserve_replans_and_fallback(monkeypatch):
    old = {"status": "ok", "step": {"solution": None, "factor": 0.0}}
    new = {
        "status": "ok",
        "step": {
            "solution": {"panels": {"x": {"shift": [[4, -3], [1, 1]]}}},
            "factor": 0.5,
        },
    }

    def propose(p, ops, m, r):
        return (old, "cut", 0.0) if m == "plain" else (new, "", 3.5)

    monkeypatch.setattr(z.lp, "propose", propose)
    assert z.replan(None, [], old, "uniform") == {"status": "fallback_cut"}
    assert z.replan(None, [], old, "reserve")["after_um"] == 3500
    new["step"]["factor"] = 1.0
    with pytest.raises(ValueError, match="bound"):
        z.replan(None, [], old, "reserve")
