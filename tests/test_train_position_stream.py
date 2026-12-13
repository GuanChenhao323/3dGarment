from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, context
from train_position_stream import paired


def test_erase_plan_preserves_indices():
    a = [OPEN + 1, OPEN + 2, FREE, NEXT, CLOSE + 1, FREE, CLOSE, END]
    b = [OPEN, OPEN, FREE, NEXT, CLOSE, FREE, CLOSE, END]
    full, classes = paired(a)
    assert classes[:, 0].tolist() == b
    assert full[:, 0].tolist() == a
    assert (
        full[:, 1:].tolist()
        == classes[:, 1:].tolist()
        == [list(s[:3]) for s in context(a)]
    )
