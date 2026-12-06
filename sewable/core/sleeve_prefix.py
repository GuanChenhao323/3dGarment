"""Prefix code with 95 levels for a single gather and 127 levels per bilateral gather."""

from math import floor, inf, isfinite, nextafter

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


def pack_center_unilateral(mask, amounts, bounds):
    """Encode a positive unilateral gather using the experimental cell-center convention."""
    maxima(bounds)
    if mask not in ("10", "01"):
        raise ValueError("Expected one active gather")
    side = mask.index("1")
    q, upper = amounts[side], bounds[side][1]
    if not 1.0 < q <= upper or amounts[1 - side] != 1.0:
        raise ValueError("Invalid unilateral source")
    cell = min(94, floor((q - 1.0) / (upper - 1.0) * 95))
    return bytes((1 + 95 * side + cell,))


def unpack_center_unilateral(wire, bounds):
    """Decode a cell-center byte given the two template ranges."""
    maxima(bounds)
    if len(wire) != 1 or not 1 <= wire[0] <= 190:
        raise ValueError("Expected a unilateral gather byte")
    side, cell = divmod(wire[0] - 1, 95)
    q = 1.0 + (cell + 0.5) * (bounds[side][1] - 1.0) / 95
    return (q, 1.0) if side == 0 else (1.0, q)


def reduce_center_unilateral(wire, bounds, decrement, *, survives=None):
    """Reduce a recorded gather. Return None when the decoder needs a survival bit."""
    original = unpack_center_unilateral(wire, bounds)
    if not isfinite(decrement) or decrement < 0:
        raise ValueError("Expected a finite nonnegative fullness decrement")
    side, cell = divmod(wire[0] - 1, 95)
    cutoff, upper = 1.0 + decrement, bounds[side][1]
    if cutoff <= 1.0:
        return original
    if cutoff >= upper:
        return (1.0, 1.0)

    def encode(q):
        amounts = (q, 1.0) if side == 0 else (1.0, q)
        return pack_center_unilateral(("10", "01")[side], amounts, bounds)

    above = nextafter(cutoff, inf)
    q = original[side]
    if encode(cutoff) == wire == encode(above):
        if survives is None:
            return None
        if type(survives) is not bool:
            raise ValueError("Expected a binary survival answer")
        if not survives:
            return (1.0, 1.0)
        high = 1.0 + (cell + 1) * (upper - 1.0) / 95
        q = max(above, (cutoff + high) / 2)
    reduced = 1.0 + max(0.0, q - cutoff)
    return (reduced, 1.0) if side == 0 else (1.0, reduced)
