from experiments.structure import grade_projected_allowances as grade


def test_projection_criteria():
    rows = [
        {
            "support": "all",
            "method": "anonymous",
            "control": c,
            "metric": k,
            "rise": 5,
            "fall": 0,
            "lo_ppm": 1,
            "leave_min": 1,
            "delta_ppm": 0,
        }
        for c, k in (
            ("attach", "joint"),
            ("mode", "verified"),
            ("mode", "t1_fail"),
            ("mode", "iou_ppm"),
            ("mode", "f1_ppm"),
        )
    ]
    assert grade.decision(rows) == {"execution": 1, "geometry": 1}
    for i, key, v in (
        (0, "rise", 4),
        (0, "leave_min", 0),
        (0, "lo_ppm", 0),
        (1, "lo_ppm", 0),
        (2, "delta_ppm", 1),
        (3, "delta_ppm", -2001),
        (4, "delta_ppm", -2001),
    ):
        x = [r.copy() for r in rows]
        x[i][key] = v
        assert grade.decision(x) == {"execution": int(i != 0), "geometry": 0}


def test_projection_published():
    from tests.test_plan_evidence_tables import read

    scores = read("allowance_projection")
    s = {(x["support"], x["method"]): x for x in scores}
    assert len(s) == len(scores) == 24
    for (t, m), r in s.items():
        assert r["n"] == grade.TAGS[t] and 0 <= r["moved"] <= r["changed"] <= r["n"]
        assert r["joint"] <= min(r[k] for k in ("self_pass", "verified", "full_rule"))
        assert r["attached"] <= min(
            r["satisfied"], s[t, "mode"]["verified"], r["full_rule"]
        )
        assert r["peak_um"] <= 10000
        if m == "attach":
            assert r["joint"] == s[t, "anonymous"]["attached"]
            for k in ("verified", "iou_ppm", "f1_ppm", "t1_fail", "t2"):
                assert r[k] == s[t, "mode"][k]
    for r in read("placement_cross"):
        if r["selector"] != "mode" or r["support"] not in grade.TAGS:
            continue
        x = s[r["support"], r["rule"]]
        assert all(x[k] == r[k] for k in x if k in r)
    for r in read("compiled_scores"):
        if r["parent"] == "mode":
            assert r["joint"] == s["all", r["method"]]["attached"]
    pairs = read("allowance_pairs")
    assert len(pairs) == 147 and read("allowance_gate") == [grade.decision(pairs)]
    for x in pairs:
        t, k = x["support"], x["metric"]
        a, b = s[t, x["method"]], s[t, x["control"]]
        if k.endswith("_ppm"):
            assert abs(a[k] - b[k] - x["delta_ppm"]) <= 1
        else:
            assert a[k] - b[k] == x["rise"] - x["fall"]
            assert round(1e6 * (a[k] - b[k]) / a["n"]) == x["delta_ppm"]
    (diag,) = read("allowance_symmetry")
    assert (
        diag["symmetric"]
        <= diag["candidates"]
        == read("compiled_support")[0]["candidates"]
    )
    for x in read("compiled_changes"):
        if x["parent"] == "mode" and x["method"] == "open":
            assert diag["correct" if x["correct"] else "wrong"] == x["conflict"]


def test_permission_figure():
    from experiments.structure.plot_compiled_allowances import ROOT, figure

    assert (ROOT / "paper" / "compiled_allowances.svg").read_text(
        encoding="utf8"
    ) == figure()
