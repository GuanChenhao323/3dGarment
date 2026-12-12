from audit_generated_vision import ARMS, ENC, keys, score, summarize


def test_new_order_not_same_as_correct_order():
    t = keys(({"a": 3, "b": 3}, [(("a", 0), ("b", 0), 0)]))
    g = {
        "meta": {},
        "panels": [{"name": s, "verts": [0] * 3, "edges": [0] * 3} for s in "ab"],
        "stitches": [[["a", 0], ["b", 0], 1]],
    }
    d = {"status": "ok", "geometry": g}
    bad = score(d, t, set(), set())
    assert bad["novel_order"] and not bad["oriented"]
    g["stitches"][0][-1] = 0
    valid = score(d, t, set(), set())
    assert all(valid.values())
    fail = score({"status": "limit"}, t, set(), set())
    assert not any(fail.values())
    rows = [
        {"group": "new_order", **{e: dict.fromkeys(ARMS, z) for e in ENC}}
        for z in (valid, bad, fail)
    ]
    table, tests = summarize(rows)
    assert all(v["n"] == 3 and v["novel_order"] == 2 and v["exact"] == 1 for v in table)
    assert all(v["tied"] == 3 for v in tests)
