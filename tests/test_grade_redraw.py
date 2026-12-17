import pytest
from grade_redraw import METRICS, blank, project_metrics


def test_failure_has_zero_fidelity_and_no_success():
    a = blank("unsupported")["scores"]
    assert sum(a.values()) == a["unsupported"] == 1
    with pytest.raises(ValueError):
        blank("unknown")


def test_incidence_and_verification_on_one_output():
    v = dict.fromkeys(METRICS, 0)
    v.update(verified=1, peak_um=10000)
    assert project_metrics(v, {"incidence": 0})["incidence_verified"] == 0
    assert project_metrics(v, {"incidence": 1})["incidence_verified"] == 1
    v["joint"] = 1
    with pytest.raises(ValueError):
        project_metrics(v, {"incidence": 1})
