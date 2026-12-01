"""Check the deployed decoder at quantization and observation boundaries."""

import argparse
from itertools import product

from cuff_receipt_response import (
    WIDTH_STEP_MM,
    latent_observation_radius,
    latent_width,
    width_level,
)
from test_cuff_wrist_memory import MIN_CHANGE


def check(wrist):
    floor = MIN_CHANGE * wrist
    first = width_level(floor)
    radius = latent_observation_radius(wrist)
    if radius <= 1e-6:
        raise ValueError("This wrist has no positive certified test radius")
    offsets = [
        -radius + 1e-6,
        -min(10.8, radius - 1e-6),
        0,
        min(10.8, radius - 1e-6),
        radius - 1e-6,
    ]
    worst = 0.0
    count = 0
    for n in range(first, first + 64):
        grid = n * WIDTH_STEP_MM
        xs = [
            max(floor, grid + delta)
            for delta in (-WIDTH_STEP_MM / 2 + 1e-7, 0, WIDTH_STEP_MM / 2 - 1e-7)
        ]
        for x, error, c in product(xs, offsets, (0.9, 0.925, 0.975, 1, 1.05, 1.1)):
            if width_level(x) != n:
                raise ValueError("Boundary probe lies in the wrong cell")
            decoded = latent_width(n % 8, wrist, max(wrist, x) + error)
            if abs(decoded - max(floor, grid)) > 1e-8:
                raise ValueError("Decoder jumped to another period")
            miss = abs(max(wrist, decoded / c) - max(wrist, x / c))
            if miss > WIDTH_STEP_MM / (2 * c) + 1e-8:
                raise ValueError("Graded circumference exceeded its bound")
            worst = max(worst, miss)
            count += 1
    return count, radius, worst


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wrist_mm", type=float)
    print(
        "checks, strict radius (mm), largest edit error (mm)",
        check(parser.parse_args().wrist_mm),
    )
