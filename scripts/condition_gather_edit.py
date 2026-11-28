"""Apply measured and donor-inferred edge lengths using the existing constraint solver."""

from sewable.check.config import CheckConfig
from sewable.solver import SolverConfig
from sewable.solver.edit import prepare_edit


def dimension(name, ref, value):
    return {
        "kind": "dimension",
        "quantity": name,
        "value": float(value),
        "soft": False,
        "define": {"kind": "edge_length", "refs": [ref]},
    }


def response_targets(
    p,
    g,
    baseline,
    slopes,
    extra,
    short,
    long,
    adapt_ease,
    *,
    primary_slopes=None,
    primary_length=None,
    regular_panels=(),
):
    """Predict secondary effects about the primary-only edit or both effects about the repaired input."""
    query = tuple(extra["define"]["refs"][0])
    if primary_slopes is not None:
        baseline = p
    shift = extra["value"] - baseline.edge(query).length()
    primary_shift = (
        primary_length - p.edge(short).length() if primary_slopes is not None else 0
    )
    targets = {
        k: max(
            0.1,
            baseline.edge(k).length()
            + slope * shift
            + (primary_slopes or {}).get(k, 0) * primary_shift,
        )
        for k, slope in slopes.items()
        if k not in (short, long, query)
    }
    targets[query] = extra["value"]
    companions = {}
    for ref, value in ((short, primary_length), (query, extra["value"])):
        mate = (ref[0], (ref[1] + 2) % 4)
        if ref[0] in regular_panels and mate not in (short, long, query):
            companions[mate] = value
    targets.update(companions)
    changed = []
    if adapt_ease:
        for c in g.by_type("ease"):
            a, b = tuple(c.args["a"]), tuple(c.args["b"])
            if (
                query not in (a, b)
                or a not in targets
                or b not in targets
                or targets[b] <= 0
            ):
                continue
            value = min(
                CheckConfig().ease_loose_ratio, max(0, targets[a] / targets[b] - 1)
            )
            if value > c.args["r_max"]:
                changed.append([list(a), list(b), c.args["r_max"], value])
                c.args["r_max"] = value
    for i, (edge, value) in enumerate(sorted(targets.items())):
        if edge != query:
            d = dimension(f"training_response_edge_{i}", edge, value)
            d["soft"] = edge not in companions
            _, g, _, _ = prepare_edit(p, g, d, SolverConfig())
    return g, changed
