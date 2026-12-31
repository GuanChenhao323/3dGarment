from tests.test_degree_forest_tables import records


def test_responsibility():
    rows = records("construction_responsibility_shared") + records(
        "construction_responsibility_structure"
    )
    t = {(r["arm"], r["epoch"], r["labels"]): r for r in rows}
    assert len(t) == len(rows) == 6
    for (a, e, k), v in t.items():
        n = v["n"]
        assert n == 10000
        assert 0 <= v["high"] <= v["plus"] <= n - v["low"] <= n
        assert v["plus"] + v["ties"] <= n
        assert (
            abs(
                v["mask_milli"]
                + v["link_milli"]
                + v["command_milli"]
                - v["total_milli"]
            )
            <= 2
        )
        if k == "structure":
            assert not v["command_milli"]
        if e == 0:
            for col in (
                "plus",
                "ties",
                "mass_milli",
                "mask_milli",
                "link_milli",
                "command_milli",
                "total_milli",
            ):
                assert t["shared", 0, "typed"][col] == v[col]
        if a == "shared":
            for col in ("mask_milli", "link_milli"):
                assert t[a, e, "typed"][col] == t[a, e, "structure"][col]
        m = min(v["mass_milli"], 1000 * n - v["mass_milli"])
        assert 0 <= m <= 500 * n
        if m != 10 * n:
            assert v["one_sided"] == int(m < 10 * n)
        if m != 400 * n:
            assert v["weak"] == int(m > 400 * n and (v["low"] + v["high"]) * 10 < n)
