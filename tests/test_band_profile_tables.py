from tests.test_degree_forest_tables import records


def test_named_and_anonymous_profile_bounds():
    rows = records("band_profile_scores")
    index = {(x["group"], x["method"]): x for x in rows}
    assert len(index) == len(rows) == 24
    for g, n in zip(
        ("all", "unseen", "novel", "missing"), (500, 111, 42, 26), strict=True
    ):
        for k in ("intact", "split", "permuted", "four", "random4", "slot"):
            x = index[g, k]
            assert x["n"] == n and n >= x["possible"] >= x["possible_named"]
            for s in ("one", "four"):
                assert x[s + "_both"] >= x[s + "_hist"] >= x[s + "_named"]
                assert (
                    x["possible_named"] >= x[s + "_named"]
                    and x["possible"] >= x[s + "_hist"]
                )
            assert x["four_hist"] >= x["one_hist"]
            assert (
                x["four_hist"]
                >= x["new_vs_height"]
                >= max(0, x["four_hist"] - x["height_hist"])
            )
        for col in ("possible", "possible_named"):
            for a, b in (("split", "four"), ("permuted", "random4")):
                assert (
                    index[g, "intact"][col]
                    <= index[g, a][col]
                    <= index[g, b][col]
                    <= index[g, "slot"][col]
                )
    for x in records("band_profile_pairs"):
        g, k, m = x["group"], x["control"], x["metric"]
        assert index[g, "four"][m] - index[g, k][m] == x["gain"] - x["loss"]
    expected = int(
        index["novel", "four"]["four_hist"] >= index["novel", "split"]["four_hist"] + 4
        and index["all", "four"]["one_hist"] >= index["all", "split"]["one_hist"]
    )
    assert records("band_profile_gate") == [{"constrain": expected}]
