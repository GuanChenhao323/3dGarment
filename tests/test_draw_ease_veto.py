from experiments.structure.draw_ease_veto import groups


def test_reuse_identical_streams():
    row = {"remove": {"keep": [], "ease": [1], "weak": [1], "random": [2]}}
    assert groups(row) == {
        "keep": "keep",
        "ease": "ease",
        "weak": "ease",
        "random": "random",
    }
    assert set(groups({"remove": dict.fromkeys(row["remove"], ())}).values()) == {
        "keep"
    }
