from fit_rooted_reader import fit
from predict_rooted_reader import predict


def test_blind_prediction_ignores_geometry_and_emitted_commands():
    g = {
        "panels": [{"name": k, "edges": [0] * n} for k, n in (("a", 3), ("b", 5))],
        "stitches": [[["a", 1], ["b", 0], 1]],
        "relations": [["gather", 1, 1.5]],
    }
    tables, _, _ = fit([g])
    expected = predict(g, tables)
    assert expected["root"]["ops"] == [["gather", ["b", 0], ["a", 1], 1.5]]
    g["relations"] = [0]
    g["panels"][0]["edges"][0] = 999
    assert predict(g, tables) == expected
