from copy import deepcopy

import audit_vertex_precision as av
import pytest


def test_only_unobservable_roundoff(monkeypatch):
    monkeypatch.setattr(
        av, "expand", lambda *args: [["seam_equal", ["p", 0], ["p", 1]]]
    )
    monkeypatch.setattr(
        av,
        "audit",
        lambda kind, c, *args: {
            "same": c["paths"]["program"]["trace"]["visual_program"]["vertices"] == {}
        },
    )
    scores = {k: {"valid": 1, "stable_cut": 0} for k in ("equal", "visual_program")}
    g = {"geometry": {"panels": [{"name": "p", "verts": [[100.0, 0.0]]}]}}
    trace = {
        "equal": {"bad": [], "vertices": {}},
        "visual_program": {"bad": [], "vertices": {"p": [[100.0 + 5e-14, 0.0]]}},
    }
    case = {"program": scores, "paths": {"program": {"trace": trace}}}
    src = deepcopy(case)

    def result():
        return av.resolve("slots", case, g, {"visual_program": [0]})

    r = result()
    assert r["same"] and r["roundoff_only"] == 1 and r["max_equal_delta_mm"] > 0
    assert src == case
    scores["equal"]["stable_cut"] = 1
    with pytest.raises(ValueError):
        result()
    scores["equal"]["stable_cut"] = 0
    trace["equal"]["bad"] = [0]
    with pytest.raises(ValueError):
        result()
    trace["equal"]["bad"] = []
    for d in (1e-8, float("nan")):
        trace["visual_program"]["vertices"]["p"][0][0] = 100.0 + d
        with pytest.raises(ValueError):
            result()
