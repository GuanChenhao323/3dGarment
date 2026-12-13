from ablate_vector_rules import policies


def test_interventions():
    a = ["gather", 0, 1.2]
    b = ["gather", 1, 1.3]
    c = ["gather", 0, 1.4]
    f = ["gather", 0, 1.1]
    pred = [a, 0, b, b, 0]
    truth = [c, a, a, 0, ["ease", 1, 0.05]]
    variants = policies(pred, truth)
    assert variants["pred"] == pred
    assert variants["amount"] == [c, 0, b, b, 0]
    assert variants["modal"] == [f, f, f, 0, 0]
    assert variants["roles"] == [a, f, f, 0, 0]
    assert variants["declared"] == [c, a, a, 0, 0]


def test_mismatched_inputs():
    import pytest

    with pytest.raises(ValueError):
        policies([0], [])
