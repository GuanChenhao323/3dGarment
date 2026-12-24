from experiments.structure.pair_magnitude_sensitivity import ARMS, MEASURES, sensitivity


def test_failures_keep_membership():
    rows = [
        {
            "scores": {k: dict.fromkeys(MEASURES, 1) for k in ARMS},
            "separated": int(i < 2),
            "unseen": int(i > 1),
            "novel": 0,
            "zero_sides": zeros,
        }
        for i, zeros in enumerate((0, 2, 1))
    ]
    tables = list(sensitivity(rows))
    assert len(tables) == 24
    for g, _, n, affected, zero, *results in tables:
        assert (n, affected, zero) == {
            "all": (3, 2, 3),
            "separated": (2, 1, 2),
            "unseen": (1, 1, 1),
            "novel": (0, 0, 0),
        }[g]
        assert results == [n - affected] * 5
