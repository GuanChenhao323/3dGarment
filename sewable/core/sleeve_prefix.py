"""Prefix code with 95 levels for a single gather and 127 levels per bilateral gather."""

from math import isfinite

from .sleeve_record import maxima, pack_sleeves, unpack_sleeves


def pack_prefix(mask, amounts, bounds):
    """Write one byte for plain/unilateral cuts and two for bilateral cuts."""
    highs = maxima(bounds)
    if len(amounts) != 2 or any(not isfinite(q) or q <= 0 for q in amounts):
        raise ValueError("Expected two positive finite sleeve settings")
    if mask == "11":
        word = pack_sleeves(mask, amounts, bounds, bilateral_bits=7)
        return bytes((word[0] | 192, word[1]))
    if mask == "00":
        return bytes([0])
    if mask not in ("10", "01"):
        raise ValueError("Unknown sleeve mask")
    side = mask.index("1")
    tick = round(
        95 * (min(highs[side], max(1.0, amounts[side])) - 1) / (highs[side] - 1)
    )
    return bytes([95 * side + max(1, tick)])


def unpack_prefix(packet, bounds):
    """Decode a complete record. A leading byte >= 192 requires a second byte."""
    highs = maxima(bounds)
    if packet and packet[0] >= 192 and len(packet) == 2:
        return unpack_sleeves(bytes([packet[0] & 63, packet[1]]), bounds)
    if len(packet) != 1 or packet[0] > 190:
        raise ValueError("Unexpected sleeve prefix or record length")
    if packet[0] == 0:
        return 1.0, 1.0
    side, offset = divmod(packet[0] - 1, 95)
    q = 1.0 + (offset + 1) * (highs[side] - 1) / 95
    return (q, 1.0) if side == 0 else (1.0, q)
