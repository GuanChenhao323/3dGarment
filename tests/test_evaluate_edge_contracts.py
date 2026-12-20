from experiments.structure.evaluate_edge_contracts import ALL, decision


def test_registered_thresholds():
    summary = {
        (support, m): {
            "incidence": 6 if support == "novel" else 310,
            "oriented": 4,
            "full": 0 if support == "novel" else 112,
        }
        for m in ALL
        for support in ("all", "novel")
    }
    assert not any(decision(summary).values())
    n = summary["novel", "coupled"]
    n.update(incidence=8, oriented=5, full=1)
    summary["all", "coupled"]["full"] = 117
    assert decision(summary) == {"graph_repeat": 1, "program_repeat": 1}
    summary["novel", "off"]["incidence"] = 8
    assert decision(summary) == {"graph_repeat": 0, "program_repeat": 1}
    summary["all", "coupled"]["incidence"] = 309
    assert not any(decision(summary).values())
