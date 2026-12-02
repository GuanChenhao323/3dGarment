"""Rounding and clearance for cross-sleeve tape measurements."""

import math


def rounded(value, step):
    return step * math.floor(value / step + 0.5)


def noise_infimum(first, second, step):
    low, high = sorted((first, second))
    center = rounded((low + high) / 2, step)
    return max(0.0, high - (center + step / 2), (center - step / 2) - low)


def score_sites(sites, refs, pairs):
    margins = [
        max(noise_infimum(refs[r][s], refs[t][s], 5) for s in sites) for r, t in pairs
    ]
    return min(margins), sum(v > 0 for v in margins), sum(margins) / len(margins)
