import pytest

from experiments.structure.seam_size_commands import split


def case(code, ok):
    return {
        "eligible": 1,
        "separated": 1,
        "novel": 0,
        "unseen": 0,
        "program": code,
        "scores": {
            "original": {"goal": 2, "drawn": 2, "rms": 2},
            "pair": {
                "goal": 1,
                "drawn": 1,
                "rms": 1,
                "located": 1,
                "cut_ok": 1,
                "length_ok": ok,
            },
        },
    }


def test_first_failed_request():
    rows = [
        case(c, ok)
        for c in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1))
        for ok in (0, 1)
    ]
    a = list(split(rows))
    assert len(a) == 12
    for r in a[:6]:
        assert list(r.values())[2:] == [8, 4, 1, 1, 1, 1, 3, 1]
    assert a[-1]["n"] == 0


def test_hierarchy():
    with pytest.raises(ValueError):
        list(split([case([0, 0, 1], 1)]))
