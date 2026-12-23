from tests.test_boundary_beam_reports import read


def test_totals():
    s = {v["mode"]: v for v in read("pinned_resize")}
    assert len(s) == 9 and int(s["hold"]["ok"]) == 242
    for v in s.values():
        assert [int(v[k]) for k in ("inputs", "parents", "attempts", "zero")] == [
            500,
            59,
            888,
            28,
        ]
        assert int(v["ok"]) == 242 + int(v["gain"]) - int(v["loss"])
        assert int(v["violated"]) == int(v["released_bad"]) + int(v["other_bad"])
        assert int(v["still"]) <= int(v["ok"]) <= 860 - int(v["cut"])
    d = read("pinned_resize_pairs")
    assert len(d) == 28
    for r in d:
        assert int(r["common"]) + int(r["gain"]) == int(s[r["mode"]]["ok"])
        assert int(r["common"]) + int(r["loss"]) == int(s[r["control"]]["ok"])
        assert int(r["groups"]) == {"rank": 59, "graph": 21}[r["grouping"]]
        assert (
            abs(
                int(r["ok"])
                - int(s[r["mode"]]["ok_ppm"])
                + int(s[r["control"]]["ok_ppm"])
            )
            <= 1
        )
