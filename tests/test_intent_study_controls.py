from pathlib import Path

import numpy as np


def test_rotating_gather_changes_body_coordinates_but_preserves_pair_distances(
    monkeypatch,
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from trace_registered_gather_motion import fields

    rest = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [3.0, 1.0, 0.0]])
    rotation = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    central = rest @ rotation + 3
    out = fields(
        {
            "uniform_1": (rest, rest),
            "uniform_2": (rest[::-1], rest[::-1]),
            "central_1": (rest, central),
            "central_2": (rest[::-1], central[::-1]),
        }
    )
    assert out["metrics"]["body"]["repeat_corrected_sq_mm"] > 0
    assert abs(out["metrics"]["pair_distances"]["repeat_corrected_sq_mm"]) < 1e-12


def test_missing_and_reversed_gather_cannot_pass_full_joint_endpoint(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from score_mixed_intent_garments import score

    eq = (("a", 0), ("b", 0))
    g = (("a", 1), ("b", 1))
    arms = {eq: [["seam_equal", *eq]], g: [["gather", *g, 1.5]]}

    def result():
        return score([eq], [(g, g[0], 150.0, 100.0)], arms)

    assert result()["all_typed_and_numeric"]
    arms[g] = [["gather", g[1], g[0], 1.5]]
    assert result()["all_typed"] and not result()["all_typed_and_numeric"]
    arms[g] = []
    assert not result()["all_typed"]
