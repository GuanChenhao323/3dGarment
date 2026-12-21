from itertools import product

from experiments.structure import placement_execution as study


def test_loss_and_gain_attribution():
    for a, b, c, d, e, f in product((0, 1), repeat=6):
        mode = study.attach(a, b, [c, 0, 0])
        attached = {"verified": a, **study.attach(a, d, [0, e, 0])}
        program = study.attach(f, d, [0, 0, 0])
        result = study.decomposition(
            {
                "mode": {"mode": mode, "program": attached},
                "program": {"program": program},
            }
        )
        assert result["gain"] == sum(
            result[k] for k in ("attach_only", "verification", "residual", "both")
        )
        assert result["gain"] - result["loss"] == program["joint"] - mode["joint"]
        assert (
            result["execution_gain"] - result["execution_loss"]
            == program["joint"] - attached["joint"]
        )
        assert result["fail_ease"] == result["gain"] * e
