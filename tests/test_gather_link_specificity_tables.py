from fractions import Fraction

from tests.test_degree_forest_tables import records


def test_link_conditional_distribution():
    dist = records("gather_link_distribution")
    rows = records("gather_link_specificity")
    equal = next(
        r
        for r in records("gather_star_assisted")
        if (r["group"], r["arm"]) == ("directed", "equal")
    )
    sizes = next(r for r in records("gather_star_sizes") if r["group"] == "directed")
    assert [r["mode"] for r in rows] == ["free", "adjacent"]
    for r in rows:
        assert r["n"] == 500 and r["directed"] == equal["n"]
        assert r["sensitive"] <= r["alternatives"] <= r["linked"] == sizes["linked"]
        assert r["always"] + r["never"] + r["sensitive"] == r["directed"]
        assert r["observed"] == equal["ok"] and all(
            r[k] == equal[k] for k in ("fixed", "harmed")
        )
        p = {
            q["passes"]: Fraction(q["num"], q["den"])
            for q in dist
            if q["mode"] == r["mode"]
        }
        assert sum(p.values()) == 1
        assert min(p) == r["always"] and max(p) == r["always"] + r["sensitive"]
        mean = sum(x * y for x, y in p.items())
        assert mean == Fraction(r["mean_num"], r["mean_den"])
        assert sum(y for x, y in p.items() if x >= r["observed"]) == Fraction(
            r["tail_num"], r["tail_den"]
        )
        assert r["eligible"] == int(r["sensitive"] >= 5 and r["observed"] - mean >= 2)
