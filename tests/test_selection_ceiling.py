from selection_ceiling import FIELDS, summarize


def row(a, b, same, pick):
    return {
        "sets": {"two": {"choice": pick, "same": same}},
        "scores": {
            "no_ease": dict.fromkeys(FIELDS, a),
            "early": dict.fromkeys(FIELDS, b),
        },
    }


def test_union_is_not_a_fixed_method():
    rows = [row(1, 0, 1, "no_ease"), row(0, 1, 1, "no_ease"), row(1, 1, 1, "no_ease")]
    b, c = summarize(rows, "all", "two", ("no_ease", "early"))
    assert b[0]["best"] == "no_ease"
    assert (b[0]["common"], b[0]["best_count"], b[0]["union"]) == (1, 2, 3)
    assert (c["same_available"], c["different_only"]) == (1, 0)


def test_fallback_can_exceed_best_fixed():
    rows = [row(1, 0, 1, "no_ease"), row(0, 1, 1, "early")]
    b, c = summarize(rows, "all", "two", ("no_ease", "early"))
    assert b[0]["beyond_best"] == 1 and b[0]["beyond_fallback"] == 0
    assert c["changed"] == 1 and c["joint"] == 2
