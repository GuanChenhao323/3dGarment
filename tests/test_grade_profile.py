from grade_profile import decisions


def test_drawing_and_superiority_are_separate():
    scores = [
        {"support": s, "method": m, "incidence": i, "oriented": o, "exact": e}
        for s in ("all", "novel")
        for m, i, o, e in [("profile", 9, 5, 5), ("joint", 6, 4, 10)]
    ]
    pairs = [
        {
            "support": "all",
            "control": m,
            "metric": "incidence",
            "lo_ppm": 12,
            "graph_lo": 0,
        }
        for m in ("joint", "totals")
    ]
    q = decisions(scores, pairs)
    assert q["draw"] and not q["design_pass"]
    scores[0]["exact"] = 10
    scores[2]["oriented"] = 4
    q = decisions(scores, pairs)
    assert q["design_pass"] and not q["draw"] and not q["graph_pass"]
