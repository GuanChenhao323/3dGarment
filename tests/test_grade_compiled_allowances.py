from experiments.structure import grade_compiled_allowances as g


def test_signs():
    a = g.signs([1, 1, 1, 2], [-1, -1, 1, 0], [3, 6, 2, 4])
    assert a["improved"] == a["harmed"] == 0 and a["sign_ppm"] == 1000000
    for n in (5, 6):
        b = g.signs(range(n), [-1] * n, [5] * n)
        assert b["improved"] == n
        assert b["significant"] == int(n >= 6)


def test_which_request_failed():
    a, b = ("a", 0), ("b", 0)
    lens = {a: 110, b: 100}
    ops = {"open": [["ease", a, b, 0.15]], "anonymous": [["seam_equal", a, b]]}
    for r, expected in [
        ((19, 19, 0.0), "sparse"),
        ((100, 92, 0.0), "conflict"),
        ((100, 99, 0.03), "clipped"),
        ((100, 99, 0.11), "accepted"),
    ]:
        if r[2]:
            ops["anonymous"] = [["ease", a, b, r[2]]]
        assert g.classify(ops, lens, {"0": {"anonymous": r}}) == expected
    ops["open"] = [["seam_equal", a, b]]
    assert g.classify(ops, lens, {}) == "unchanged"
