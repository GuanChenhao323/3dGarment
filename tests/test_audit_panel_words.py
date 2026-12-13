import pytest
from audit_panel_words import (
    CLOSE,
    END,
    FREE,
    NEXT,
    OPEN,
    compressed,
    decode,
    expand,
    live_pairs,
    vocabulary,
    words,
)


def test_literal():
    tokens = [OPEN + 3, FREE, OPEN, NEXT, CLOSE + 1, FREE, CLOSE, END]
    ws = words(tokens)
    assert list(live_pairs(ws)) == [(0, ws[0]), (2, ws[1])]
    assert decode(ws) == [OPEN, FREE, OPEN, NEXT, CLOSE, FREE, CLOSE, END]
    for train in [[], [ws[:1]], [ws[1:]], [ws]]:
        lex = vocabulary(train, 1)
        rev = {v: k for k, v in lex.items()}
        assert expand(compressed(ws, lex), rev) == decode(ws)
        assert not vocabulary(train, 2)


def test_error():
    for seq in [
        [END],
        [FREE, END],
        [FREE, FREE, FREE, NEXT, END],
        [CLOSE, OPEN, FREE, NEXT, END],
    ]:
        with pytest.raises(ValueError):
            expand(seq, {})
    with pytest.raises(ValueError):
        words([OPEN, OPEN, CLOSE, END])
