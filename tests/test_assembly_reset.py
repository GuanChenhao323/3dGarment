from check_assembly_reset import milestone, summary


def states(gaps, cross=-1):
    return [
        {
            "frame": i,
            "gap_um": g,
            "remote": int(i == cross),
            "same": 0,
            "across": int(i == cross),
        }
        for i, g in enumerate(gaps)
    ]


def test_first_milestone():
    assert milestone(states([60, 50, 10], 1), 100, 2) == (1, False)
    assert milestone(states([60, 50, 10], 1), 100, 10) == (2, False)
    assert milestone(states([60, 50, 10], 2), 100, 2) == (1, True)
    assert milestone(states([60, 50, 11]), 100, 10) == (None, False)


def test_closure_before_credit():
    def batch(g, c):
        seq = states([4000, g], c)
        return [
            {"clear": i < 6, "both": seq, "sew": seq, "start_um": 10000}
            for i in range(7)
        ]

    b = batch(1000, 1)
    assert summary(batch(2001, -1), b)["sewreset_gate.csv"][0]["advance"] == 0
    assert summary(batch(2000, -1), b)["sewreset_gate.csv"][0]["advance"] == 1
    z = summary(batch(1000, 1), b)
    assert z["sewreset_gate.csv"][0]["free_conflicts"] == 1
    assert z["sewreset_counts.csv"][0]["closed_half"] == 0
