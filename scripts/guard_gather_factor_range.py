"""Preserve each currently valid gather history within a range of possible design ratios."""

import argparse
import math
from functools import partial
from pathlib import Path

from project_marked_rectangle import project_panels

from sewable.core.constraints import GATHER_MIN


def protected_range(long_side, short_side, factor, uncertainty, tol=3.0):
    """Return the inverse ratios allowed by the model band and the incoming seam."""
    if long_side <= 0 or not math.isfinite(factor) or factor < 1 + GATHER_MIN:
        return None
    lo = 0 if math.isinf(uncertainty) else 1 / (factor * (1 + uncertainty))
    hi = min(1 / (1 + GATHER_MIN), (1 + uncertainty) / factor)
    lo = max(lo, (short_side - tol) / long_side)
    hi = min(hi, (short_side + tol) / long_side)
    return (lo, hi) if lo <= hi else None


def guard_factors(pattern, local, *, uncertainty):
    protected = []
    for op in local.values():
        if op[0] != "gather":
            continue
        a, b = (tuple(k) for k in op[1:3])
        bounds = protected_range(
            pattern.edge(a).length(), pattern.edge(b).length(), op[3], uncertainty
        )
        if bounds is not None:
            protected.append((a, b, bounds))

    def retained(candidate):
        for a, b, (lo, hi) in protected:
            new_a, new_b = candidate.edge(a).length(), candidate.edge(b).length()
            if max(abs(new_a * lo - new_b), abs(new_a * hi - new_b)) > 3.0 + 1e-8:
                return False
        return True

    return retained


def editors():
    return {
        name: partial(
            project_panels, factor_guard=partial(guard_factors, uncertainty=w)
        )
        for name, w in (
            ("exact", 0.0),
            ("one_pct", 0.01),
            ("two_pct", 0.02),
            ("five_pct", 0.05),
            ("all_factors", math.inf),
        )
    }


if __name__ == "__main__":
    from test_seams_after_coordinate_repair import run

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cohort", choices=["broad", "original", "replication", "fresh", "fresh-broad"]
    )
    for name in ("root", "study", "out"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    run(
        a.root, a.study, a.out, a.cohort, editor=project_panels, other_editors=editors()
    )
