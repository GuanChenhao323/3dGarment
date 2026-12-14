import sys
from pathlib import Path

import pytest

from tests.test_shared_endpoint_bound import chain

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from measure_paired_execution import measure


def status():
    return {
        "generation_rejected": 0,
        "relation_rejected": 0,
        "solver_failed": 0,
        "no_match": 1,
        "ok": 0,
        "t2": 0,
        "complete": 0,
        "verified": 0,
        "joint": 0,
        "n_pred": 2,
    }


def test_no_match_reuses_vertices_without_changing_declaration():
    p, ops = chain(90)
    for panel in p.panels.values():
        panel.endpoints.append((len(panel.vertices) - 1, 0))
        panel.edges.append(type(panel.edges[0])(panel.vertices[-1], panel.vertices[0]))
    q = p.copy()
    q.panels["b"].vertices[1, 1] += 8
    q.panels["c"].vertices[1, 1] += 8
    proof = {
        "methods": {
            "earlier": {
                "vertices": {k: v.vertices.tolist() for k, v in q.panels.items()}
            },
            "original": {"owner": "earlier", "max_l1_mm": 8, "ops": ops},
        }
    }
    got = measure(p, ops, status(), proof, "original")["scores"]
    assert got["fixed"] == 2 and got["self"] == 1 and got["self_verified"] == 0
    with pytest.raises(ValueError):
        measure(p, ops[::-1], status(), proof, "original")
    proof["methods"]["original"]["max_l1_mm"] = 10
    with pytest.raises(ValueError):
        measure(p, ops, status(), proof, "original")


def test_rejection_is_not_vacuously_satisfied():
    got = measure(
        None, None, dict(status(), no_match=0, generation_rejected=1), {}, "original"
    )
    assert got["scores"]["self"] == got["scores"]["evaluated"] == 0
