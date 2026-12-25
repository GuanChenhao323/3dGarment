import pytest

from experiments.structure import grade_garment_curve as m


def test_witness():
    z = m.witness([(0, 1.1, 1.15), (64, 1.55, 1.81), (128, 2.9, 3)])
    assert len(z) == 9
    assert m.witness([(16, 1.2, 1.4), (16, 1.6, 1.7)]) is None
    assert m.witness([(0, 2.6, 3)]) is None


def test_inverse_curve():
    item = {"median": [[0, 1]], "decisions": {"original": [["gather", 0, 1.1]]}}
    z = m.fit_possible({"gather": [[0, 0, 1.1, 100, 0]]}, [[0, 0, 1.1, 100]], item)
    assert len(z) == 9
    with pytest.raises(ValueError, match="Float witness"):
        m.fit_possible({"gather": [[0, 0, 1.1, 100, 0]]}, [[0, 0, 2, 100]], item)


def test_gate():
    a = {"original": 2, "edge": 3, "shuffle": 4, "hidden": 5, "garment": 7}
    z = {"all": {"garment": 144, "original": 144}, "separated": a}
    assert m.decision(z)["advance"]
    a["shuffle"] = 7
    assert not m.decision(z)["advance"]
