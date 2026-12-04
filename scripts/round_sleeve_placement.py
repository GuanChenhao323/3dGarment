"""Compare source decisions after rounding individual CAD panel translations in millimetres."""

import numpy as np
from stress_sleeve_placement import distances

STEPS = (0.0, 0.1, 0.5, 1.0, 2.0, 5.0)
METHODS = (
    "paper",
    "placement",
    "guarded",
    "matched_grid",
    "matched_tie_query",
    "source_ruler_bit",
)


def relative_positions(points, step=0.0):
    if step:
        points = np.rint(points / step) * step
    return points[..., 0, :] - points[..., 1, :]


def classify(refs, observed):
    dist = distances(refs, observed)
    return (
        bool(np.argmin(dist)),
        float(abs(dist[0] - np.min(dist[1:]))),
        float(np.min(dist)),
    )


def evaluate(observed, refs, baseline, actions, geometric, source):
    orig = relative_positions(observed)
    candidates = relative_positions(refs)
    original, _, initial_distance = classify(candidates, orig)
    if (
        original != bool(int(baseline["selected"]))
        or abs(initial_distance - float(baseline["residual_mm"])) > 1e-7
    ):
        raise ValueError("Unrounded receipt differs from registered reference")
    rows = []
    for step in STEPS:
        received = relative_positions(observed, step)
        direct, margin, _ = classify(candidates, received)
        matched, grid_margin, _ = classify(relative_positions(refs, step), received)
        moved = float(distances(received[None], orig)[0])
        budget = float(np.sqrt(3) * step)
        ask = margin <= 2 * budget
        tied = grid_margin <= 1e-9
        if moved > budget + 1e-8 or (not ask and direct != original):
            raise ValueError("Rounding exceeds the geometric certificate")
        for method, flag, asked in (
            ("paper", geometric, False),
            ("placement", direct, False),
            ("guarded", source if ask else direct, ask),
            ("matched_grid", matched, False),
            ("matched_tie_query", source if tied else matched, tied),
            ("source_ruler_bit", source, True),
        ):
            r = actions[flag]
            rows.append(
                {
                    "challenge": step,
                    "method": method,
                    "available": 1,
                    "selected": int(flag),
                    "ask": int(asked),
                    "moved_mm": moved,
                    "margin_mm": margin,
                    "matched_margin_mm": grid_margin,
                    "repair": r["repair"],
                    "edit": r["edit"],
                    "joint": r["joint"],
                }
            )
    return rows
