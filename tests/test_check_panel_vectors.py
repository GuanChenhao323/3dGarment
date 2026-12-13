from check_panel_vectors import ARMS, COMPARISONS, EXTRA, bounds


def test_known_inputs():
    assert set(ARMS) == {m for a in COMPARISONS for m in a}
    assert bounds({"status": "limit"}, []) == dict.fromkeys(EXTRA, 0)
