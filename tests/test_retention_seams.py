from experiments.structure.retention_seams import analyze


def test_both_repairs_and_harms():
    rows = [
        {"a": {"repair": x, "harm": y, "matched": 10, "choices": {"own": int(i < 4)}}}
        for i, (x, y) in enumerate(((0, 0), (2, 0), (0, 1), (4, 2), (3, 0)))
    ]
    z, delta = analyze(rows, "a", "own")
    assert delta == [0, -2, 1, -2, 0]
    assert z["change"] == -3 and z["net"] == 3 and z["lost"] == 6 and z["avoided"] == 3
    assert all(z[k] == 1 for k in ("both", "neither", "repair_only", "harm_only"))
    assert analyze(rows, "a", "projected")[0]["net"] == 6
