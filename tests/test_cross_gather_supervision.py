import pytest

pytest.importorskip("torch")
from cross_gather_supervision import PAIRS, route


def test_reuse_follows_amount_source_only_on_identical_directions():
    d = {"rank": 1, "status": "ok", "geometry": {"stitches": [None, None]}}
    a = ["gather", 0, 1.10]
    b = ["gather", 1, 1.10]
    r = {
        "rank": 1,
        "status": "ok",
        "program": [a, 0],
        "measured": [["gather", 0, 2.5], ["ease", 1, 0.01]],
    }
    assert route(d, r, "program", "measured") == "measured"
    assert route(d, r, "measured", "program") == "median_count"
    for choices in ([b, 0], [0, a], [0, 0]):
        assert route(d, dict(r, measured=choices), "program", "measured") == "solve"
    assert route(d, dict(r, measured=[0, 0]), "measured", "program") == "equal_count"
    with pytest.raises(ValueError):
        route(d, dict(r, program=[a]), "measured", "program")
    with pytest.raises(ValueError):
        route(d, r, "program", "program")


def test_contrasts_change_exactly_one_head():
    codes = {
        "median_count": "pp",
        "measured": "mm",
        "program_measured": "pm",
        "measured_program": "mp",
    }
    assert len(set(PAIRS)) == 4
    for a, b in PAIRS:
        assert [(x, y) for x, y in zip(codes[a], codes[b], strict=True) if x != y] == [
            ("p", "m")
        ]


def test_failed_generation_inherited():
    v = {"rank": 4, "status": "invalid"}
    assert route(v, v, "program", "measured") == "equal_count"
