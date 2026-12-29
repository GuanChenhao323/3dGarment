import pytest

from experiments.structure import project_panel_swap as project


def test_boundaries_of_screen():
    base = {
        "n": 500,
        "iou_ppm_sum": 350000000,
        "f1_ppm_sum": 350000000,
        "t1_fail": 71,
        "complete": 187,
    }
    z = {**base, "complete": 192, "f1_ppm_sum": 349000000}
    assert project.screen.gate(z, base)["expand"] == 1
    for field, val in (("complete", 191), ("f1_ppm_sum", 348999999), ("t1_fail", 72)):
        assert not project.screen.gate({**z, field: val}, base)["expand"]
    with pytest.raises(ValueError):
        project.screen.gate({**z, "n": 42}, base)


def test_frozen_population():
    items = [
        {"input": {"corner_draw": "fixed"}},
        {"input": {"corner_draw": "fixed"}, "novel": 0},
    ]
    assert project.apply(10, items, {}, False) == {"selected": 0}
    items[0]["drawings"] = {
        m: {"drawing": {"status": "limit"}, "peak_from_coupled_um": 0}
        for m in project.draw.train.MODES
    }
    items[0]["operations"] = []
    assert project.apply(10, items, {}, True)["selected"] == 1
    items[1]["novel"] = 1
    r = project.apply(10, items, {}, False)
    assert r["selected"] and r["entries"]["swap"]["rejection"] == "limit"
    items[1]["input"]["corner_draw"] = "changed"
    with pytest.raises(ValueError):
        project.apply(10, items, {}, False)
