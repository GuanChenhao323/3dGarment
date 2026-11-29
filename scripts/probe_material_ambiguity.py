"""Construct two sewing maps with identical CAD, total ease and end notches."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from probe_native_notch_registration import NOTCH_MM, coupon, measure


def envelope(x, short, long, lower=1.0, upper=2.0):
    """Sharp bounds on long-side material position given both endpoints."""
    x = np.asarray(x, dtype=float)
    if not (
        short > 0 and 0 < lower <= upper and lower * short <= long <= upper * short
    ):
        raise ValueError("Lengths incompatible with local feed bounds")
    if not np.all((x >= 0) & (x <= short)):
        raise ValueError("Position outside short edge")
    lo = np.maximum(lower * x, long - upper * (short - x))
    hi = np.minimum(upper * x, long - lower * (short - x))
    return lo, hi


def run(out):
    rows = []
    with TemporaryDirectory(dir=out.parent) as work:
        for short in (180, 280):
            middle = short - 2 * NOTCH_MM
            for excess in (0, 5, 15, 25):
                long = short + excess
                path = Path(work) / f"coupon_{short}_{excess}_specification.json"
                path.write_text(json.dumps(coupon(short, excess, "whole")))
                # Include only the two notches and the slope change for each map.
                # Read the held-out midpoint from actual sewn vertex correspondences.
                for side, knot in (("late", middle - excess), ("early", excess)):
                    x = np.unique([0.0, knot, middle])
                    bound = 0 if side == "late" else 1
                    y = envelope(x, middle, middle + excess)[bound]
                    marks = [
                        [1 - (u + NOTCH_MM) / short, 1 - (v + NOTCH_MM) / long]
                        for u, v in reversed(list(zip(x, y, strict=True)))
                    ]
                    probes = [NOTCH_MM, short / 2, short - NOTCH_MM]
                    expected = (
                        NOTCH_MM
                        + envelope(
                            np.asarray(probes) - NOTCH_MM, middle, middle + excess
                        )[bound]
                    )
                    for resolution in (0.5, 1.0):
                        measured = measure(
                            path, short, excess, resolution, {0: marks}, probes
                        )
                        np.testing.assert_allclose(
                            measured["mapped_mm"], expected, atol=1e-6, rtol=0
                        )
                        rows.append(
                            dict(
                                short_mm=short,
                                excess_mm=excess,
                                allocation=side,
                                resolution_cm=resolution,
                                probes_mm=probes,
                                **measured,
                            )
                        )
    with out.open("x") as f:
        json.dump({"local_feed_bounds": [1, 2], "cases": rows}, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args().out)
