from anonymous_pattern import CLOSE, END, NEXT, OPEN
from predict_live_address import decode, subset
from train_live_address import VARIANTS


def test_preserves_scores_and_empty_beam():
    a = [OPEN] * 3 + [NEXT] + [CLOSE] * 3 + [END]
    for m in VARIANTS:
        assert decode([], m)["picks"]["mean"] is None
        block = decode(
            [
                {"actions": a, "logp": -9.0},
                {"actions": a[:-4] + [CLOSE + 1, CLOSE, CLOSE, END], "logp": -12.0},
            ],
            m,
        )
        assert subset(block)["picks"]["mean"] == 0
        assert subset(block)["beam"][0]["actions"] == a
