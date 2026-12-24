from experiments.structure.draw_soft_veto import adapter, removals, unique


def test_locations():
    codes = [["gather", 0, 1.1], 0, ["gather", 1, 1.4]]
    dec = {"base": codes, "probs": [[0.4, 0.5, 0.1], [1, 0, 0], [0.1, 0.1, 0.8]]}
    remove = removals(4, dec, {"interval_10": {(4, 2)}, "weak_10": {(7, 1)}})
    assert remove == {"keep": [], "soft": [2], "weak": [], "within": [0]}
    assert unique(remove)["weak"] == "keep"
    r = adapter(dec, remove)
    assert r["remove"]["random"] == [0] and r["remove"]["ease"] == [2]
