from experiments.structure.grade_neutral_lookup import overlap


def test_overlap_keeps_regressions_and_separates_equal_successes():
    rows = []
    for late, equal, local in ((1, 0, 1), (1, 0, 0), (0, 0, 1), (0, 1, 1), (1, 1, 0)):
        scores = {
            k: {"signed_verified": v}
            for k, v in zip(
                ("late", "equal10", "local"), (late, equal, local), strict=True
            )
        }
        rows.append({"scores": scores, "gain": int(late > equal)})
    assert overlap(rows, "local") == {
        "arm": "local",
        "shared": 1,
        "late_only": 1,
        "control_only": 1,
        "late_wins_outside": 1,
        "control_wins_outside": 2,
    }
