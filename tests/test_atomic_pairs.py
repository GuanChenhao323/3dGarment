from experiments.structure.audit_atomic_pairs import violations


def test_pairwise_exclusions():
    k = ("a", "b")
    opts = [(), (1, 2), (2, 3)]
    assert violations(k, (1,), opts) == {"companion"}
    assert violations(k, (1, 3), opts) == {"companion", "conflict"}
    assert violations(k, (1, 2, 3), opts) == {"conflict"}
    assert violations(k, (1, 2, 4), opts) == {"absent_link"}
    assert not violations(k, (1, 2, 3), [(), (1, 2), (1, 3), (2, 3)])
    assert violations(("p",), (1, 1, 0), [(), (1, 0, 0), (0, 1, 0)]) == {"state_pair"}
    assert not violations(("p",), (1, 1, 1), [(), (1, 1, 0), (1, 0, 1), (0, 1, 1)])
    assert violations(("p",), (1, 1, 1), [(), (1, 1, 0)]) == {"state"}
