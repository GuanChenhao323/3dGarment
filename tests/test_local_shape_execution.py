import pytest
from report_local_shape_execution import STAGES, side


def test_incorrect_program_can_still_pass_geometric_checks():
    z = {**dict.fromkeys(STAGES, 1), "verified": 1, "joint": 0, "full_rule": 0}
    assert side(z, True) == "full_rule"
    assert side(z, False) == "pass"
    with pytest.raises(ValueError):
        side({**z, "joint": 1}, True)


def test_rematching_is_required_even_if_t2_passes():
    z = {**dict.fromkeys(STAGES, 1), "verified": 0, "joint": 0, "stable_cut": 0}
    assert side(z, True) == side(z, False) == "stable_cut"
