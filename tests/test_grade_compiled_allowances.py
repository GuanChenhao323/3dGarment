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


def test_published_resizes():
    from tests.test_plan_evidence_tables import read

    scores = read("compiled_scores")
    idx = {(r["parent"], r["method"]): r for r in scores}
    assert len(idx) == len(scores) == 18
    earlier = {(r["parent"], r["method"]): r for r in read("placement_edits")}
    program = {
        (r["selector"], r["label"]): r
        for r in read("placement_execution")
        if r["support"] == "all" and r["selector"] == r["geometry"]
    }
    for (k, m), r in idx.items():
        assert r["scheduled"] == 500 and r["parents"] == g.ed.N[k]
        assert 0 <= r["joint"] <= min(r["self_pass"], r["full_rule"]) <= r["parents"]
        assert r["error"] == r["false"] + r["miss"]
        assert r["allowed"] == earlier[k, "mode"]["allowed"]
        if m in ("mode", "program"):
            assert all(v == r[t] for t, v in earlier[k, m].items() if t in r)
            assert r["joint"] == program[k, m]["joint"]
        if m in ("direction", "named", "anonymous"):
            a, b = idx[k, "mode"], idx[k, "open"]
            assert a["false"] <= r["false"] <= b["false"]
            assert a["miss"] >= r["miss"] >= b["miss"]
            assert a["self_pass"] <= r["self_pass"] <= b["self_pass"]
    pairs = read("compiled_pairs")
    assert len(pairs) == 15
    assert read("compiled_gate") == [g.decision(scores, pairs)]
    for x in pairs:
        k = x["parent"]
        assert (
            abs(
                idx[k, "anonymous"]["error_ppm"]
                - idx[k, x["control"]]["error_ppm"]
                - x["delta_ppm"]
            )
            <= 1
        )
        assert x["better"] + x["worse"] <= g.ed.N[k]
        assert x["improved"] + x["harmed"] <= x["groups"]
    for x in read("compiled_changes"):
        k = x["parent"]
        assert x["extra"] == sum(x[t] for t in g.TAGS)
        if x["method"] == "open":
            for t, m in (("extra", "open"), ("accepted", "anonymous")):
                a, b = idx[k, "mode"], idx[k, m]
                assert x[t] == (
                    a["miss"] - b["miss"] if x["correct"] else b["false"] - a["false"]
                )
    (support,) = read("compiled_support")
    for m in g.model.CONTEXT:
        assert (
            support[m + "_clipped"]
            <= support[m + "_supported"]
            <= support["candidates"] - support[m + "_sparse"]
        )
