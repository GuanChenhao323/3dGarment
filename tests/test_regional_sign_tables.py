from tests.test_degree_forest_tables import records


def index(name, n):
    rows = records(name)
    data = {(r["group"], r["arm"]): r for r in rows}
    assert len(rows) == len(data) == n
    return data


def test_regional_scores():
    t = index("regional_sign_scores", 24)
    c = index("regional_sign_ceiling", 15)
    switches = index("regional_sign_mixed", 12)
    old = index("construction_mixture", 27)
    parents = index("construction_mixture_choices", 6)
    metrics = ("both", "incidence", "oriented", "exact", "full")
    for k, v in t.items():
        assert v["n"] == {"all": 500, "unseen": 111, "novel": 42}[k[0]]
        assert (
            v["n"] - v["failed"]
            >= v["both"]
            >= v["incidence"]
            >= v["oriented"]
            >= v["exact"]
            >= v["exact_full"]
        )
        assert (
            v["oriented"]
            >= v["kind"]
            >= v["donor"]
            >= v["full"]
            >= v["exact_full"]
            >= 0
        )
        if k in old:
            assert old[k] == v
            continue
        g, arm = k
        r = switches[k]
        assert r["both_mixed"] + r["neither"] <= v["n"]
        assert r["available"] == v["n"] + r["both_mixed"] - r["neither"]
        assert (
            0
            <= r["new_choice"]
            <= r["changed"]
            <= r["mixed_choice"]
            <= v["n"] - r["neither"]
        )
        assert r["new_choice"] <= r["any_outside"] <= r["outside"] <= r["available"]
        if arm.endswith("splice"):
            assert r["outside"] == 0
        for m in metrics:
            assert parents[g, "shared"][m + "_either"] == c[g, "whole"][m]
        for m in (*metrics, "exact_full"):
            assert v[m] <= c[k][m] <= v["n"]
            assert c[k][m] - c[g, "whole"][m] == r[m + "_gain"]
            assert 0 <= r[m + "_requires"] <= min(r[m + "_gain"], r["any_outside"])
    arm = "height_resolve"
    a = c["novel", arm]
    train = int(
        a["incidence"] >= max(11, 2 + c["novel", "random_resolve"]["incidence"])
        and a["exact"] >= 6
        and c["all", arm]["full"] >= c["all", "whole"]["full"]
    )
    w = t["all", arm]
    draw = int(
        not w["failed"]
        and w["full"] >= 125
        and w["oriented"] >= 320
        and t["novel", arm]["incidence"] >= 8
    )
    assert records("regional_sign_gate") == [{"draw": draw, "train": train}]


def test_regional_contrasts():
    by_view = {
        "scores": index("regional_sign_scores", 24),
        "ceiling": index("regional_sign_ceiling", 15),
    }
    rows = records("regional_sign_pairs")
    assert (
        len(rows)
        == 3 * (7 * 18 + 4 * 6)
        == len({(r["view"], r["group"], r["control"], r["metric"]) for r in rows})
    )
    for r in rows:
        data = by_view[r["view"]]
        a = data[r["group"], r["arm"]]
        b = data[r["group"], r["control"]]
        m = r["metric"]
        assert a[m] - b[m] == r["higher"] - r["lower"]
        assert r["higher"] + r["lower"] <= a["n"]
        assert abs(1e6 * (a[m] - b[m]) / a["n"] - r["delta"]) <= 0.5
