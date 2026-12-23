"""Keep failures in the pipeline and distinguish paired response counts from parents."""

from tests.test_boundary_beam_reports import read


def test_transfer_denominators_and_replay():
    old = {r["strategy"]: r for r in read("envelope_projection")}
    totals = read("resize_transfer")
    assert len(totals) == len({(v["generator"], v["strategy"]) for v in totals}) == 26
    for v in totals:
        n, m = {"geometry": (59, 952), "program": (58, 888)}[v["generator"]]
        assert int(v["inputs"]) == 500 and int(v["common"]) == 47
        assert int(v["parents"]) == n and int(v["attempts"]) == m
        assert abs(int(v["all_ppm"]) - int(v["ok_ppm"]) * n / 500) < 1
        assert int(v["ok"]) + int(v["missed"]) + int(v["zero"]) <= m
        name = v["strategy"]
        if name == "declared":
            assert v["cert"] == "na"
        else:
            assert 0 <= int(v["cert"]) <= int(v["ok"])
        if (
            v["generator"] == "program"
            and "envelope_band" not in name
            and name != "declared"
        ):
            prior = old[name.replace("_equal_", "_")]
            for f in ("attempts", "zero", "ok", "ok_ppm", "cert", "motion_um", "cut"):
                assert v[f] == prior[f]


def test_transfer_pairs():
    scores = {(v["generator"], v["strategy"]): v for v in read("resize_transfer")}
    rows = read("resize_transfer_pairs")
    assert len(rows) == 36
    for r in rows:
        x = r["generator"]
        a, b = scores[x, r["strategy"]], scores[x, r["control"]]
        assert int(r["gain"]) + int(r["common"]) == int(a["ok"])
        assert int(r["loss"]) + int(r["common"]) == int(b["ok"])
        assert abs(int(a["ok_ppm"]) - int(b["ok_ppm"]) - int(r["ok"])) <= 1
        assert 0 <= int(r["same_motion"]) <= int(a["attempts"])
        if r["control"] == "declared":
            assert r["strategy"] == "robust_equal_band"
            assert [int(r[f]) for f in ("gain", "loss", "same_motion")] == {
                "program": [0, 0, 550],
                "geometry": [0, 0, 628],
            }[x]
