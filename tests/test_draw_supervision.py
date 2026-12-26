import pytest

from experiments.structure import draw_supervision as m


def test_no_hidden_commands_or_selection():
    p = {"actions": [1, 2], "stitches": [[0, 1, 0]], "mode": [0], "operations": [0]}
    source = {
        "direct": p,
        "marginal": {"failure": "limit"},
        "shuffled": {**p, "operations": [["ease", 1, 2]]},
    }
    owners, active = m.groups(source)
    assert owners == {"direct": "direct", "marginal": None, "shuffled": "direct"}
    rules = active["direct"]["rules"]
    assert (
        rules["direct_mode"]
        == rules["direct_predicted"]
        == rules["equal"]
        != rules["shuffled_predicted"]
    )
    with pytest.raises(ValueError):
        m.groups({**source, "direct": source["shuffled"]})
