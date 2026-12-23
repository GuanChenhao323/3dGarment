from experiments.structure import grade_port_drift as m


def test_rematch_terms_and_fallback_labels():
    a = m.allocation(600, 700, 400)
    assert a["edge"] == 100 and a["panel"] == -300 and a["net"] == -200
    raw = {"joint": 0, "attached": 1, "take": 0}
    v = {
        "raw": raw,
        "complete_equal": raw,
        "complete_program": {"take": 1},
        "always_program": {},
    }
    scores, flags = m.guarded(v, {"program": {"take": False}})
    assert scores["guard_program"]["joint"] == 1
    assert scores["guard_equal"]["joint"] == raw["joint"] == 0
    assert flags == {"program": 1, "equal": 0}
