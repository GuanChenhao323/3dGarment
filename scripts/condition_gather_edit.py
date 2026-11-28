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


def response_targets(p, g, baseline, slopes, extra, short, long, adapt_ease):
    """Soft lengths are relative to the same solver's primary-only edit."""
    query = tuple(extra["define"]["refs"][0])
    shift = extra["value"] - baseline.edge(query).length()
    targets = {
        k: max(0.1, baseline.edge(k).length() + slope * shift)
        for k, slope in slopes.items()
        if k not in (short, long, query)
    }
    targets[query] = extra["value"]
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
            d["soft"] = True
            _, g, _, _ = prepare_edit(p, g, d, SolverConfig())
    return g, changed
