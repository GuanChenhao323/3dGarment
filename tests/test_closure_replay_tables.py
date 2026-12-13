from tests.test_completed_tables import rows


def test_exhaustive_states():
    table = rows("closure_check_states")
    assert len(table) == 12
    cells = {(r["support"], r["method"]): r for r in table}
    for score in rows("closure_cross_closure"):
        r = cells[score["support"], score["method"]]
        assert (
            r["n"]
            == score["n"]
            == sum(
                r[k]
                for k in (
                    "rejected",
                    "no_match",
                    "pass",
                    "default",
                    "reference",
                    "both",
                )
            )
        )
        assert r["pass"] == score["t2"]
        assert r["rejected"] == score["generation_rejected"]


def test_paired_t2_changes():
    t = rows("closure_check_changes")
    assert len(t) == 100
    contrasts = {
        (r["support"], r["method"], r["control"]): r
        for r in rows("closure_cross_contrasts")
        if r["metric"] == "t2"
    }
    for (s, m, b), v in contrasts.items():
        if (m, b) in (("ss", "es"), ("se", "ee"), ("interaction", "zero")):
            continue
        for a, c, d in ((m, b, "lower"), (b, m, "higher")):
            group = [
                r for r in t if (r["support"], r["method"], r["base"]) == (s, a, c)
            ]
            assert {r["kind"] for r in group} == {
                "unmatched",
                "seam_equal",
                "ease",
                "modal",
                "nonmodal",
            }
            for r in group:
                assert (
                    r["losses"]
                    == v[d]
                    == sum(
                        r[k]
                        for k in (
                            "rejected",
                            "no_match",
                            "default",
                            "reference",
                            "both",
                        )
                    )
                )
                assert 0 <= r["affected"] <= min(r["losses"], r["failed"])
                assert 0 <= r["requested_gather"] <= r["failed"]
                if r["kind"] == "unmatched":
                    assert (
                        r["default"] + r["both"]
                        <= r["affected"]
                        <= r["default"] + r["both"] + r["no_match"]
                    )
                else:
                    assert r["affected"] <= r["reference"] + r["both"] + r["no_match"]
