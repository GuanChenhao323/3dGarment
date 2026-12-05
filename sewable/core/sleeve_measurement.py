"""Three-byte bilateral records for native sleeve repair, with measurement-based copy decisions."""

from math import isfinite

from .sleeve_record import maxima, pack_sleeves, unpack_sleeves


def _ticks(values, maxima_, levels):
    if len(values) != 2 or any(not isfinite(v) or v <= 0 for v in values):
        raise ValueError("Expected two positive finite sleeve ratios")
    return [
        max(1, round((min(hi, max(1.0, v)) - 1) * levels / (hi - 1)))
        for v, hi in zip(values, maxima_, strict=True)
    ]


def _residues(values, centers, highs, subdivisions=8, radius=7):
    if len(values) != 2 or any(not isfinite(v) or v <= 0 for v in values):
        raise ValueError("Expected two positive finite sleeve measurements")
    offsets = [
        round((v - q) / ((hi - 1) / (127 * subdivisions)))
        for v, q, hi in zip(values, centers, highs, strict=True)
    ]
    return tuple(
        k + radius if -radius <= k <= radius else 2 * radius + 1 for k in offsets
    )


def pack_measured_pair(amounts, measured, bounds):
    """Store an authored bilateral gather and the measured offsets on its original paper."""
    if len(amounts) != 2 or any(q <= 1 for q in amounts):
        raise ValueError("Expected two authored gathers")
    prefix = pack_sleeves("11", amounts, bounds, bilateral_bits=7)
    offsets = _residues(measured, unpack_sleeves(prefix, bounds), maxima(bounds))
    return prefix + bytes([(offsets[0] << 4) | offsets[1]])


def read_measured_pair(wire, measured, bounds):
    """Return decoded amounts and which received sleeve measurements match that source cell."""
    if len(wire) != 3 or wire[0] >> 6 != 0:
        raise ValueError("Invalid measured bilateral record")
    q = unpack_sleeves(wire[:2], bounds)
    src = divmod(wire[2], 16)
    cur = _residues(measured, q, maxima(bounds))
    return q, tuple(x != 15 and x == y for x, y in zip(src, cur, strict=True))


def pack_shape_pair(amounts, measured, directions, bounds):
    """Store two seven-bit fullness values plus a direction and three-bit residual per side."""
    if len(amounts) != 2 or any(q <= 1 for q in amounts):
        raise ValueError("Expected two authored gathers")
    if len(directions) != 2 or any(d not in (0, 1) for d in directions):
        raise ValueError("Expected a binary orientation for each sleeve")
    prefix = pack_sleeves("11", amounts, bounds, bilateral_bits=7)
    codes = _residues(measured, unpack_sleeves(prefix, bounds), maxima(bounds), 4, 3)
    left, right = [(int(d) << 3) | c for d, c in zip(directions, codes, strict=True)]
    return prefix + bytes([(left << 4) | right])


def pack_precise_pair(amounts, bounds):
    if len(amounts) != 2 or any(q <= 1 for q in amounts):
        raise ValueError("Expected two authored gathers")
    left, right = _ticks(amounts, maxima(bounds), 2047)
    return ((3 << 22) | (left << 11) | right).to_bytes(3, "big")


def read_precise_pair(wire, measured, flags, bounds):
    """Match the received measured state and eleven-bit level using the same three-byte budget."""
    if len(wire) != 3 or wire[0] >> 6 != 3 or len(flags) != 2:
        raise ValueError("Invalid eleven-bit bilateral record")
    highs = maxima(bounds)
    word = int.from_bytes(wire, "big")
    src = ((word >> 11) & 2047, word & 2047)
    if 0 in src:
        raise ValueError("Active gather has zero level")
    cur = _ticks(measured, highs, 2047)
    q = tuple(1 + t * (hi - 1) / 2047 for t, hi in zip(src, highs, strict=True))
    return q, tuple(
        bool(flag) and 1.0 <= v <= hi + 0.5 * (hi - 1) / 2047 and x == y
        for flag, x, y, v, hi in zip(flags, src, cur, measured, highs, strict=True)
    )
