import pytest
from draw_panel_vectors import ARMS, proposals


def test_preserve_rejection():
    raw = {"status": "limit"}
    rows = proposals(None, None, None, None, None, raw, [])
    assert all(rows[m] == {"drawing": raw} for m in ARMS)


def test_bad_geometry_requires_explicit_policy():
    with pytest.raises(ValueError):
        proposals(
            None,
            None,
            [1],
            None,
            None,
            {"status": "generation_rejected", "geometry": {}},
            [],
        )
