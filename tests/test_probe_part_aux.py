from probe_part_aux import count, group_rows


def test_same_prefix():
    rows = [
        {
            "tokens": [1, k],
            "panels": [
                {
                    "start": 1,
                    "truth": {"degree": k},
                    "aligned": {"both": {"degree": k}},
                    "shifted": {"both": {"degree": 3 - k}},
                }
            ],
        }
        for k in [1, 2]
    ]
    groups = group_rows(rows)
    v = count(groups, "degree", "both", "ambiguous")
    assert v["panels"] == v["correct"] == 2
    assert v["shifted"] == 0 and v["exchange_milli"] == 1000
    assert count(groups, "degree", "both", "first") is None
    rows[1]["tokens"][0] = 2
    assert count(group_rows(rows), "degree", "both", "ambiguous") is None


def test_unknown():
    v = {
        "start": 0,
        "truth": {"identity": -1},
        "aligned": {"identity": {"identity": 1}},
        "shifted": {"identity": {"identity": 1}},
    }
    r = count({(): [v]}, "identity", "identity", "first")
    assert r["unknown"] == r["panels"] == 1 and r["correct"] == 0
