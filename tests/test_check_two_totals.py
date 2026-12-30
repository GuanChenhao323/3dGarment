from pathlib import Path

import pytest


def test_contact_levels(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from experiments.structure.check_two_totals import direct

    def sample(edges, n=4):
        return dict.fromkeys(range(n), 8), [
            ((a, i * 2), (b, i * 2 + 1), 0) for i, (a, b) in enumerate(edges)
        ]

    a = sample([(0, 1), (0, 1), (1, 1)])
    b = sample([(2, 3), (2, 3), (3, 3)])
    assert all(direct(a, b).values())
    assert not direct(a, sample([(2, 3), (2, 3), (3, 3)], 5))["panels"]
    c = direct(a, sample([(2, 3), (2, 3), (1, 1)]))
    assert c["external"] and not c["self_contacts"]
    d = direct(a, sample([(2, 3), (3, 3), (3, 3)]))
    assert d["self_contacts"] and not d["incidence"]
