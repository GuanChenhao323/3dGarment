"""An incoming seam must preserve its pointer order and flip at a splice."""

from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN
from audit_panel_splices import chain, index, join, parse, rebuild


def path(a, b, flip=0, full=True):
    t = [OPEN + flip] + [FREE] * a + [NEXT, CLOSE] + [FREE] * b + [END]
    return parse(t, full)


def test_join():
    target = path(2, 3)
    src = [path(2, 2), path(3, 3)]
    db = index(src)
    z = chain(target, db)
    assert len(z) == 2 and z == join(target, db, db)
    rebuild(target, z, [src, src])
    assert len(chain(target, index([*src, target]))) == 1
    assert not chain(target, index([src[0], path(3, 3, 1)]))
    assert path(2, 2, full=False) == path(3, 3, full=False)


def test_multiblock():
    def sequence(a, b, c):
        return parse(
            [OPEN]
            + [FREE] * a
            + [NEXT, CLOSE, OPEN]
            + [FREE] * b
            + [NEXT, CLOSE]
            + [FREE] * c
            + [END],
            True,
        )

    t = sequence(2, 2, 2)
    s = [sequence(2, 3, 3), sequence(3, 2, 3), sequence(3, 3, 2)]
    db = index(s)
    z = chain(t, db)
    assert len(z) == 3
    assert not join(t, db, db)
    rebuild(t, z, [s] * 3)


def test_pointer_order():
    t = parse(
        [
            OPEN + 1,
            OPEN,
            OPEN + 1,
            NEXT,
            CLOSE + 1,
            CLOSE,
            FREE,
            NEXT,
            CLOSE,
            FREE,
            FREE,
            END,
        ],
        True,
    )
    assert t[1] == ((), (1, 0, 1), (1,), ())
