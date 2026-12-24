import pytest

from experiments.structure import equal_count_mapping as m


def test_only_compatible_denominator():
    seq = [{"reason": k} for k in ("panel", "signed", "order", "panel", "order")]
    a, b = m.decisions({"program": seq, "geometry": seq[:-2]})
    assert (
        a["compatible"] == 3
        and a["majority"]
        and b["compatible"] == 2
        and not b["majority"]
    )


def test_no_match_is_failure():
    old = {"matches": {"runs": {"complete": 0}}}
    x = {"complete": 0, "verified": 0, "joint": 0}
    assert m.update(None, None, None, old, None, None, x) == (x, 0)
    with pytest.raises(ValueError):
        m.tables([])
