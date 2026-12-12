import math

import numpy as np
import pytest
from anonymous_pattern import (
    CLOSE,
    END,
    FREE,
    NEXT,
    OPEN,
    START,
    context,
    decode_rule,
    plan,
    supervision,
)
from edge_program import meta


def specimen():
    names = ["z", "a"]
    links = [[["a", 0], ["z", 0], 1], [["z", 1], ["z", 2], 0]]
    panels = [
        {
            "name": n,
            "verts": [[0, 0], [30, 0], [30, 40], [0, 40]],
            "edges": [["line"], ["quad", [1, -2]], ["arc", 2], ["cubic", [-1, 0], [1, 0]]],
            "place": [0, 0, 0, 0, 0, 0],
        }
        for n in names
    ]
    return {
        "meta": meta(names, links),
        "panels": panels,
        "stitches": links,
        "relations": [["ease", 1, 0.02], ["gather", 0, 1.25]],
    }


def test_reindex_with_self_join_and_flip():
    x = specimen()
    g, tokens, _, _, _, order, codes = supervision(x)
    assert tokens == [OPEN + 3, OPEN, CLOSE, FREE, NEXT, CLOSE, FREE, FREE, FREE, END]
    assert g["stitches"] == [
        [["p000", 1], ["p000", 2], 0],
        [["p001", 0], ["p000", 0], 1],
    ]
    assert [codes[k] for k in order] == x["relations"][::-1]
    assert g["panels"][1]["verts"] == x["panels"][1]["verts"]
    x["relations"] = [0, 0]
    assert supervision(x)[1] == tokens


@pytest.mark.parametrize(
    "tokens",
    [
        [CLOSE],
        [END],
        [OPEN, FREE, FREE, END],
        [OPEN, CLOSE, END],
        [FREE, FREE, FREE, END],
        [OPEN, CLOSE, CLOSE, END],
        [OPEN, CLOSE, FREE, END, FREE],
        [START],
        [OPEN, CLOSE, FREE],
    ],
)
def test_illegal_programs(tokens):
    with pytest.raises(ValueError):
        context(tokens)


def test_non_stack_closing_order():
    _, links, positions = plan([OPEN, OPEN + 1, CLOSE + 1, CLOSE, END])
    assert positions == [0, 1]
    assert links[0][1][1] == 2 and links[1][1][1] == 3
    for cls in range(1, 5):
        s = np.zeros(10)
        s[cls] = 1
        s[cls + 5] = math.log(1.2)
        kind, side, v = decode_rule(s)
        assert side == (cls - 1) % 2 and kind == ("gather" if cls >= 3 else "ease")
        assert v == pytest.approx(1.2 if cls >= 3 else 0.2)
