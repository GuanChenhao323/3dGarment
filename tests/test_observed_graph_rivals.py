import pytest


def test_rival_cases(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from experiments.structure.observed_graph_rivals import status

    assert status(3.0, 1.0, 2.0) == "seen_decisive"
    assert status(3.0, 1.0, 1.0) == "new_only"
    assert status(3.0, 2.99999, 2.0) == "tie"
    with pytest.raises(ValueError):
        status(3.0, 1.0, 3.1)
