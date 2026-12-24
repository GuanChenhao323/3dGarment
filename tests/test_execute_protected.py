import pytest

from experiments.structure import execute_protected as m
from sewable.gen.stitch_program import compact


def draft(width=108):
    return compact(
        {
            "meta": {
                "units": "mm",
                "n_panels": 2,
                "n_stitches": 1,
                "compact_mirror": 0,
            },
            "panels": [
                {
                    "name": k,
                    "verts": [[0, 0], [w, 0], [w, 100], [0, 100]],
                    "edges": [["line"]] * 4,
                }
                for k, w in (("a", 100), ("b", width))
            ],
            "stitches": [[["a", 0], ["b", 0], 1]],
            "relations": [0],
        }
    )


def test_no_reference_needed():
    p, x = m.execute(draft(), [["gather", 1, 1.1]])
    assert 0 < x["motion"] <= 10.00001 and x["unmet"] == 0
    assert x["primary"][0][0] == "seam_equal"
    assert len(p.stitches) == 1
    _, y = m.execute(draft(), [["gather", 1, 1.1]], lookup_primary=True)
    assert y["motion"] == 0 and y["unmet"] == 0
    assert y["primary"][0][1] == ["b", 0]


def test_table_hides_program(monkeypatch):
    def mock(g, t):
        assert "relations" not in g
        return {"procedure": [0]}, [1, 0, 0, 0]

    monkeypatch.setattr(m, "predict", mock)
    _, r = m.from_program(draft(100), None)
    assert r["coverage"] == [1, 0, 0, 0] and r["motion"] == 0


def test_rejections_propagate():
    for a in ([], [0, 0], [["gather", 1, 0.75]]):
        with pytest.raises(ValueError):
            m.execute(draft(), a)
    with pytest.raises(ValueError):
        m.execute(draft().replace('"relations":[0]', '"relations":[]'), [0])
