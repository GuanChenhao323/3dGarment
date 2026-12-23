from experiments.structure import grade_contact_preference as g


def test_exact_graph_does_not_imply_contour():
    z = g.grade({"old": 3, "local": 2}, {3: (1, 1), 2: (0, 1)}, (0, 0), 1)
    assert z["local"] == {"changed": 1, "graph": 1, "contour": 0, "recovered": 1}
    assert z["old"]["graph"] == z["old"]["recovered"] == 0


def test_opposed_design_errors():
    rows = []
    for i, correct in enumerate([0, 1]):
        winners = dict.fromkeys(g.src.METHODS, 0)
        winners["local"] = 1
        rows.append(
            {
                "scores": g.grade(winners, {0: (0, 0), 1: (1, 0)}, (correct, 0), 0),
                "group": i,
            }
        )
    r = next(
        x
        for x in g.contrasts(rows, "all")
        if x["method"] == "local" and x["control"] == "old" and x["metric"] == "graph"
    )
    assert r["gain"] == r["loss"] == 1 and r["delta_ppm"] == 0


def test_no_control_or_contour_shortcut():
    a = {
        "local": {"graph": 317, "contour": 185},
        "old": {"graph": 317, "contour": 185},
        "shuffle": {"graph": 316},
    }
    b = {
        k: {"graph": n}
        for k, n in zip(("local", "old", "base", "shift"), [6, 4, 5, 5], strict=True)
    }
    assert g.gate(a, b)
    for key in ("base", "shift", "old", "local"):
        h = {**b, key: {"graph": 5 if key in ("local", "old") else 6}}
        assert not g.gate(a, h)
    a["local"]["contour"] -= 1
    assert not g.gate(a, b)
