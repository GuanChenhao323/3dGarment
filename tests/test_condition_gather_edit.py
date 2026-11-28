import pytest

from scripts.condition_gather_edit import dimension, response_targets
from sewable.solver.fixtures import bodice_ease_case


@pytest.mark.parametrize(
    "adapt,partner_supported,expected",
    [(True, True, 0.08), (False, True, 0.03), (True, False, 0.03)],
)
def test_soft_targets_and_directed_ease(adapt, partner_supported, expected):
    p, graph = bodice_ease_case()
    query, partner, companion = ("front", 2), ("sleeve", 3), ("front", 4)
    value = p.edge(query).length() * 0.88
    slopes = {companion: 0.4}
    if partner_supported:
        slopes[partner] = 0.0
    out, changes = response_targets(
        p,
        graph,
        p,
        slopes,
        dimension("query", query, value),
        ("back", 0),
        ("front", 0),
        adapt,
    )
    bounds = {tuple(c.args["b"]): c.args["r_max"] for c in out.by_type("ease")}
    assert bounds[query] == pytest.approx(expected)
    assert bounds["back", 2] == pytest.approx(0.03)
    assert bool(changes) == (adapt and partner_supported)
    targets = {
        tuple(out.quantities[c.args["quantity"]].refs[0]): c
        for c in out.by_type("dimension")
        if c.args["quantity"].startswith("training_response_edge_")
    }
    assert set(targets) == set(slopes) and all(c.soft for c in targets.values())
    assert targets[companion].args["value"] == pytest.approx(
        p.edge(companion).length() + 0.4 * (value - p.edge(query).length())
    )
