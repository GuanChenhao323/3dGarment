from grade_quadrant_plans import METHODS, gate


def choice(local=4, novel=3, exact=-5, lo=0):
    scores = [
        {
            "method": k,
            "support": tag,
            "incidence": v,
            "exact": 30 + (exact if k == "principal" else 0),
        }
        for tag, counts in [
            ("all", (3, local, 5)),
            ("novel", (0, 1, novel)),
            ("outside", (0, 0, 2)),
        ]
        for k, v in zip(METHODS, counts, strict=True)
    ]
    return gate(
        scores,
        [
            {
                "method": "principal",
                "control": "mixed",
                "metric": "incidence",
                "graph_lo": lo,
                "lo_ppm": 2,
            }
        ],
    )


def test_coverage_cannot_justify_ordinary_drawing():
    assert choice()["coverage"] and not choice()["draw"]
    assert not choice(exact=-6)["coverage"]
    assert not choice(novel=2)["coverage"]
    assert choice(exact=0, lo=1)["draw"]
    assert not choice(local=5, exact=0, lo=1)["draw"]
