import pytest
from grade_contour_amounts import CONTROLS, METHODS, normalize, summarize_pairs


def test_same_graph_pair_dependencies():
    def design(i, value, side=1):
        scores = {
            k: {
                "full_rule": int(k == "emitted_contour"),
                "verified": 1,
                "joint": 0,
                "side": side,
            }
            for k in METHODS
        }
        return {
            "rank": i,
            "key": "x",
            "requests": {"a": ["gather", ("y", 0), value, 100]},
            "scores": scores,
        }

    v = summarize_pairs([design(1, 1.1), design(2, 1.5), design(3, 1.5, 0)])
    a, b = [r for r in v if r["method"] == "emitted_contour"]
    assert (a["both"], a["covered"], b["both"], b["covered"]) == (2, 3, 1, 2)
    assert all(not r["both"] for r in v if r["method"] == "procedure")


def test_rejected_drawings():
    rejected = {
        "generation_rejected": 1,
        "solver_failed": 0,
        "matched": 0,
        "complete": 0,
        "kind": 0,
        "side": 0,
    }
    z = {"scores": dict.fromkeys(CONTROLS, rejected)}
    out = normalize({"key": None, "owners": {}}, z)
    assert set(out["scores"]) == set(METHODS)
    assert all(r["generation_rejected"] for r in out["scores"].values())
    with pytest.raises(ValueError):
        normalize({"key": "k", "owners": {}}, z)
