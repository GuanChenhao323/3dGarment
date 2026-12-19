from neutral_assembly import tables


def test_thresholds_and_pair_counts():
    def record(h):
        s = {"height": h, "top": h + 10, "turns": 1, "below": h + 10 < 35}
        return {
            "opening": {"states": dict.fromkeys(("40", "60", "239"), s)},
            "state": dict.fromkeys(
                (
                    "f40_remote",
                    "f60_remote",
                    "f239_remote",
                    "inside",
                    "strain95_ppm",
                    "converged",
                ),
                0,
            ),
        }

    rows = [
        {"arm": "source", "original": record(a), "neutral": record(b) if b else None}
        for a, b in [(910, 955), (960, 900), (980, 20), (940, None)]
    ]
    orig, new = tables(rows, ("source",), 940, 0, 850)["neutral_assembly.csv"][-2:]
    assert orig["retained"] == 3
    assert new["n"] == 4 and new["completed"] == 3
    assert new["gain"] == 1 and new["loss"] == 2
    assert new["retained"] == 1 and new["native_retained"] == 2
    assert new["whole_loss"] == 1 and new["native_loss"] == 0
