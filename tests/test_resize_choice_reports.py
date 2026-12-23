from tests.test_boundary_beam_reports import read


def test_certified_choices():
    data = read("resize_choice")
    idx = {(x["source"], x["method"]): x for x in data}
    assert len(data) == len(idx) == 14
    for (k, m), z in idx.items():
        assert [int(z[f]) for f in ("inputs", "parents", "attempts", "zero")] == [
            500,
            58,
            888,
            20,
        ]
        assert (
            int(z["cert"])
            <= int(z["ok"])
            == sum(int(z[f]) for f in ("both", "reader_won", "guard_won"))
        )
        assert (
            sum(int(z[f]) for f in ("both", "neither", "guard_only", "reader_only"))
            == 888
        )
        if m in ("fallback", "protected", "robust"):
            assert int(z["ok"]) == 748
        if m == "protected":
            assert int(z["cert"]) == 461
    for r in read("resize_choice_pairs"):
        a, b = (
            idx[r[i], r[j]] for i, j in (("source", "method"), ("other", "control"))
        )
        assert int(r["gain"]) + int(r["common"]) == int(a["ok"])
        assert int(r["loss"]) + int(r["common"]) == int(b["ok"])
        assert abs(int(a["ok_ppm"]) - int(b["ok_ppm"]) - int(r["ok"])) <= 1
