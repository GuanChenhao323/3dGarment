from grade_rivals import decide


def test_independent_draw_decisions():
    rows = [
        {"support": s, "method": m, "incidence": i, "oriented": o, "exact": e}
        for s in ("novel", "all")
        for m, i, o, e in (
            ("profile", 8, 6, 182),
            ("joint", 6, 4, 177),
            ("cyclic", 9, 5, 172),
            ("closest", 12, 7, 171),
        )
    ]
    a, b = decide(rows)
    assert a["draw"] and a["over_profile"] == 1
    assert not b["draw"] and b["over_profile"] == 4
