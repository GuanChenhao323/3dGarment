import pytest

from experiments.structure import port_agreement as z


def test_only_one_new_witness_per_case():
    old = {"mix": 0, "profiles": 1, "graph": 0}
    a = {
        "original": 0,
        "full": 0,
        "relaxed": 1,
        "profile_bound": 1,
        "full_truncated": 0,
        "relaxed_truncated": 0,
    }
    b = {**a, "full": 1}
    assert z.compare(a, b, old, True)["role"] == 1
    assert z.compare(a, a, old, True)["order"] == 1
    with pytest.raises(ValueError):
        z.compare(a, b, old, False)
    with pytest.raises(ValueError):
        z.compare(a, {**a, "relaxed": 0}, old, True)
