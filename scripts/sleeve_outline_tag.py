"""Recover agreed vertex cells from a short tag and two reflected sleeve outlines."""

import hashlib
from itertools import product

import numpy as np


def cells(points):
    return np.floor(points + 0.5).astype("<i4")


def outline_tag(outline, bits):
    raw = np.asarray(outline, dtype="<i4").tobytes()
    digest = hashlib.blake2s(raw, digest_size=2).digest()
    return int.from_bytes(digest, "little") % (1 << bits)


def recover(observed, tag, bits):
    left, right = cells(observed)
    options = [list(dict.fromkeys((tuple(l), tuple(r)))) for l, r in zip(left, right)]
    if sum(len(pair) == 2 for pair in options) > 12:
        return observed.copy(), 0
    matches = [choice for choice in product(*options) if outline_tag(choice, bits) == tag]
    result = observed.copy()
    if matches:
        candidates = np.asarray(matches)
        agreed = np.all(candidates == candidates[0], axis=(0, 2))
        # Equal cells already meet the resolution of the record. Preserve their raw coordinates.
        update = agreed & np.any(left != right, axis=1)
        result[:, update] = candidates[0, update]
    return result, len(matches)
