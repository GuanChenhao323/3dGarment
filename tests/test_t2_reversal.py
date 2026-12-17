from itertools import product

from t2_reversal import summarize


def test_removing_unmatched_failures_preserves_other_failures():
    for m, f, s, x in product((False, True), repeat=4):
        flags = summarize(m, f, s, x)
        assert int(not (m or f or s or x)) + flags["fallback_only"] == int(
            not (m or s or x)
        )
        assert flags["both"] == int(m and f)
