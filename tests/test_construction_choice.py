from experiments.structure.predict_construction_mixture import select


def test_sign_choice_includes_normalization():
    a = {"score": -9.0, "regret": 0.1}
    b = {"score": -7.0, "regret": 0.2}
    assert select(a, b) == dict(b, plus=1)
    assert select(a, a) == dict(a, plus=0)
    for v in (select(a, {"failure": "timeout"}), select({"failure": "timeout"}, a)):
        assert "failure" in v and "plus" not in v
