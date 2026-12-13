from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, context
from panel_interfaces import pieces, proposals, replace


def block(t, i, j):
    return next(p for p in pieces(t) if (p.i, p.j) == (i, j))


def test_bypass_and_internal():
    # A waiting seam skips the edit. The donor opens a local seam before closing
    # its inlet, so the new pointer must jump over two positions instead of one.
    h = bytes(
        [
            OPEN,
            OPEN + 1,
            FREE,
            NEXT,
            CLOSE + 1,
            FREE,
            OPEN,
            NEXT,
            CLOSE,
            CLOSE,
            FREE,
            END,
        ]
    )
    d = bytes(
        [
            OPEN,
            FREE,
            FREE,
            NEXT,
            OPEN,
            CLOSE + 1,
            FREE,
            NEXT,
            CLOSE,
            OPEN,
            FREE,
            NEXT,
            CLOSE,
            FREE,
            FREE,
            END,
        ]
    )
    p = block(h, 1, 2)
    q = block(d, 1, 3)
    assert p.key("local") == q.key("local")
    assert p.key("locked") != q.key("locked")
    v = replace(h, p, q, "local")
    assert v[5] == CLOSE + 2
    assert v[-4:] == h[-4:]
    context(v)
    new = block(v, 1, 3)
    assert new.start == p.start and new.end == p.end
    assert new.norm == q.norm
    assert replace(v, new, p, "local") == h
    options = proposals([h, d])
    assert any(bytes(x["actions"]) == v for x in options["local"])
    assert all(bytes(x["actions"]) != v for x in options["locked"])


def test_flip_and_identity():
    h = bytes([OPEN, FREE, FREE, NEXT, CLOSE, FREE, FREE, END])
    a = bytes([OPEN + 1, FREE, FREE, FREE, NEXT, CLOSE, FREE, FREE, FREE, END])
    for p in pieces(h):
        assert replace(h, p, p, "locked") == h
    assert block(h, 1, 2).key("local") != block(a, 1, 2).key("local")
    assert not any(proposals([h, a]).values())
