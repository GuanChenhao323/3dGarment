from tests.test_completed_tables import rows


def test_displacement_accounting():
    data = rows("closure_motion")
    t = {(r["support"], r["pair"], r["metric"]): r for r in data}
    assert len(data) == len(t) == 6 * 8 * 3
    for (group, pair, metric), row in t.items():
        assert (
            row["n"]
            == {
                "all": 500,
                "unseen": 111,
                "both": 86,
                "gained": 25,
                "lost": 6,
                "neither": 383,
            }[group]
        )
        assert 0 <= row["above20"] <= row["above10"] <= row["drawn"] <= row["n"]
        assert row["median_um"] <= row["p95_um"] <= row["max_um"]
        if pair in ("equal_ee", "separate_ss"):
            assert row["above10"] == 0
        for k in ("above10", "above20", "max_um", "p95_um", "median_um"):
            assert (
                t[group, pair, "coordinate"][k]
                >= t[group, pair, "translated"][k]
                >= t[group, pair, "rigid_lower"][k]
            )
        if group == "all":
            assert row["drawn"] == 485
            for k in ("above10", "above20", "drawn"):
                assert (
                    sum(
                        t[g, pair, metric][k]
                        for g in ("gained", "lost", "both", "neither")
                    )
                    == row[k]
                )
