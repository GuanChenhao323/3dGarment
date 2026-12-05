"""Sparse bilateral cubic-control corrections in a shared chord frame, in millimetres.

The source and receiver must share front-cap endpoints, their ordering, template
control coordinates, and units. Both arguments use native dimensionless cubic
handles in the tangent/normal chord frame. Other edges are outside the guarantee.
"""

from itertools import combinations
from math import isfinite

import numpy as np

STEP_MM = 2.8
HALF_BUDGET_MM = 1.49


def _controls(pair):
    a = np.asarray(pair, dtype=float)
    if a.shape != (2, 2, 2) or not np.isfinite(a).all():
        raise ValueError("Expected two finite pairs of cubic handles")
    return a


def _chords(values):
    v = tuple(float(x) for x in values)
    if len(v) != 2 or any(x <= 0 or not isfinite(x) for x in v):
        raise ValueError("Expected two positive chord lengths in mm")
    return v


def control_upper_mm(a, b, chord_mm):
    """The two interior cubic Bernstein weights sum to at most 3/4."""
    return float(0.75 * chord_mm * np.linalg.norm(a - b, axis=1).max())


def _signed_bytes(tick):
    value = 2 * tick if tick >= 0 else -2 * tick - 1
    out = bytearray()
    while value >= 128:
        out.append(128 | (value & 127))
        value >>= 7
    out.append(value)
    return bytes(out)


def _select(authored, anchor, chord, subset):
    tick = [round(float(v)) for v in ((authored - anchor) * chord / STEP_MM).ravel()]
    nonzero = [i for i, x in enumerate(tick) if x]
    choices = (
        (idx for n in range(len(nonzero) + 1) for idx in combinations(nonzero, n))
        if subset
        else [nonzero]
    )
    best = None
    for idx in choices:
        decoded = anchor.copy()
        for i in idx:
            decoded.flat[i] += STEP_MM * tick[i] / chord
        bound = control_upper_mm(authored, decoded, chord)
        if bound > HALF_BUDGET_MM:
            continue
        mask = sum(1 << i for i in idx)
        payload = b"".join(_signed_bytes(tick[i]) for i in idx)
        key = (len(payload), bound, mask)
        if best is None or key < best[0]:
            best = (key, mask, payload)
    if best is None:
        raise ValueError("No representable control correction meets the source budget")
    return best[1:]


def pack_cap_controls(authored, template, chords_mm, *, subset=True):
    original, anchor = _controls(authored), _controls(template)
    left, right = [
        _select(x, y, c, subset)
        for x, y, c in zip(original, anchor, _chords(chords_mm), strict=True)
    ]
    return bytes([left[0] | (right[0] << 4)]) + left[1] + right[1]


def decode_cap_controls(wire, template, chords_mm):
    if not wire:
        raise ValueError("Missing cap-control mask")
    decoded = _controls(template).copy()
    chords = _chords(chords_mm)
    pos = 1
    for i in range(8):
        if not wire[0] & (1 << i):
            continue
        start = pos
        value = shift = 0
        while True:
            if pos >= len(wire):
                raise ValueError("Truncated cap-control integer")
            byte = wire[pos]
            pos += 1
            value |= (byte & 127) << shift
            if byte < 128:
                break
            shift += 7
        tick = -(value // 2) - 1 if value % 2 else value // 2
        if not tick or wire[start:pos] != _signed_bytes(tick):
            raise ValueError("Noncanonical cap-control integer")
        decoded.flat[i] += STEP_MM * tick / chords[i // 4]
    if pos != len(wire) or not np.isfinite(decoded).all():
        raise ValueError("Invalid cap-control payload")
    return decoded


def restore_cap_controls(wire, received, template, chords_mm):
    chords = _chords(chords_mm)
    decoded = decode_cap_controls(wire, template, chords)
    current = _controls(received)
    keep = tuple(
        control_upper_mm(r, d, c) <= HALF_BUDGET_MM
        for r, d, c in zip(current, decoded, chords, strict=True)
    )
    for i, ok in enumerate(keep):
        if ok:
            decoded[i] = current[i]
    return decoded, keep
