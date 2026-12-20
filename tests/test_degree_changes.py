import pytest

from experiments.structure.audit_degree_changes import METRICS, inspect, split


def test_transitions_do_not_infer_that_degree_compatibility_is_sufficient():
    after = dict.fromkeys(METRICS, 1)
    prior = dict.fromkeys(METRICS, 0)
    for key, cause in (
        ("degree", "missing_degree"),
        ("graph", "missing_graph"),
        ("sewn", "missing_order"),
        ("program", "missing_detail"),
    ):
        assert split(prior, after, "program") == cause
        prior[key] = 1
    assert split(prior, after, "program") is None
    assert split(prior, after, "exact") == "missing_detail"


def test_excluded_degrees_cannot_yield_graph():
    out = {
        "scores": {**dict.fromkeys(METRICS, 0), "width": 1},
        "items": [dict.fromkeys(METRICS, 0)],
        "proof": {"miss": 1, "slots": [0], "available": []},
    }
    assert inspect(out)["degree"] == 0
    out["scores"]["graph"] = 1
    out["items"][0]["graph"] = 1
    with pytest.raises(ValueError):
        inspect(out)
