"""Exercise image contrast, score caching and candidate identity on synthetic inputs."""

import math

import draw_graph_candidates as draw
import pytest
import rank_bundle_graphs as rerank
import torch


def test_image_contrast_averages_probabilities():
    probs = torch.tensor([0.5, 0.1, 0.9], dtype=torch.float64)
    assert rerank.delta(probs.log()) == pytest.approx(
        {"sum": math.log(0.5), "contrast": 0.0}
    )
    assert rerank.delta(probs.log() - 10000)["contrast"] == pytest.approx(
        0.0, abs=1e-10
    )


def test_ranking_uses_the_joint_cost_and_image_contrast(monkeypatch):
    calls = []

    def evaluate(model, images, actions, verify):
        calls.append((model, actions[0]))
        # The shared model prefers the common plan marginally for the query.
        # Only the Program head finds the alternative unusual for other images.
        probs = (
            [0.7, 0.7, 0.7]
            if actions == [0]
            else [0.6, 0.01, 0.03]
            if model == "P"
            else [0.6, 0.6, 0.6]
        )
        return torch.tensor(probs, dtype=torch.float64).log()

    monkeypatch.setattr(rerank, "loglikes", evaluate)
    candidates = [
        {"actions": [0], "fine": 0, "broad": 0.3},
        {"actions": [1], "fine": 0.5, "broad": 0.1},
    ]
    plans = {k: {"candidates": candidates, "choice": 1} for k in ("ordinary", "graphs")}
    models = {"program": "P", "geometry": "G"}
    out = rerank.rank(models, None, plans, False)
    assert len(calls) == len(set(calls)) == 4
    for k in plans:
        assert out[k]["picks"] == {
            "mass": 1,
            "geometry_sum": 0,
            "program_sum": 0,
            "geometry_contrast": 0,
            "program_contrast": 1,
        }
    candidates[1]["fine"] = 20
    assert (
        rerank.rank(models, None, plans, False)["graphs"]["picks"]["program_contrast"]
        == 0
    )


def test_pool_local_selection_does_not_index_the_shared_cache():
    built = []

    def build(plan):
        i = plan["picks"][0]
        built.append(i)
        return {
            "drawing": i,
            "codes": dict.fromkeys(draw.POLICIES, i),
            "quality": {"program": i, "anonymous": 0.4, "equal": -i},
        }

    def pool(indices):
        return {"candidates": [{"picks": [i]} for i in indices]}

    plans = {"ordinary": pool([0, 1, 2]), "graphs": pool([0, 3, 1])}
    old = {
        "rank": 114,
        "drawings": {"program": 0},
        "codes": dict.fromkeys(draw.POLICIES, 0),
    }
    out = draw.render(114, plans, old, build)
    assert built == [0, 1, 2, 3]
    g = out["choices"]["graphs"]
    assert g["indices"] == [0, 3, 1]
    assert g["select"] == {"program": 1, "anonymous": 0, "equal": 0}
    assert out["draws"][g["indices"][g["select"]["program"]]]["drawing"] == 3
    old["codes"]["program"] = 1
    with pytest.raises(ValueError, match="Baseline"):
        draw.render(114, plans, old, build)
