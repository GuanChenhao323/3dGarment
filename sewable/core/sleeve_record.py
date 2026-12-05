"""Binary record of the original gather state of two independently editable sleeves."""

from copy import deepcopy
from math import isfinite

LEVELS = 63


def maxima(bounds):
    if len(bounds) != 2 or any(
        not (isfinite(lo) and isfinite(hi) and lo <= 1 < hi) for lo, hi in bounds
    ):
        raise ValueError("Expected left and right fullness ranges containing unity")
    return [hi for lo, hi in bounds]


def pack_sleeves(mask, ratios, bounds, *, bilateral_bits=6):
    """Use six bits per active sleeve or the two-byte bilateral extension."""
    if bilateral_bits not in (6, 7):
        raise ValueError("Bilateral precision must be six or seven bits")
    if mask not in ("00", "01", "10", "11") or len(ratios) != 2:
        raise ValueError("Expected two sleeve settings")
    bits = bilateral_bits if mask == "11" else 6
    levels = (1 << bits) - 1
    # Two bytes headed by 00 are disjoint from all legacy records.
    payload = 0 if bits == 7 else int(mask, 2)
    width = 2
    for active, ratio, hi in zip(mask, ratios, maxima(bounds), strict=True):
        if not isfinite(ratio) or ratio <= 0:
            raise ValueError("Invalid sleeve length ratio")
        if active == "1":
            tick = max(1, round((min(hi, max(1.0, ratio)) - 1.0) / (hi - 1.0) * levels))
            payload = (payload << bits) | tick
            width += bits
    pad = (-width) % 8
    return (payload << pad).to_bytes((width + pad) // 8, "big")


def unpack_sleeves(packet, bounds):
    """Read the canonical byte representation using the shared template bounds."""
    highs = maxima(bounds)
    if not packet:
        raise ValueError("Empty sleeve record")
    mask = f"{packet[0] >> 6:02b}"
    bits = 7 if len(packet) == 2 and mask == "00" else 6
    if bits == 7:
        mask = "11"
    levels = (1 << bits) - 1
    width = 2 + bits * mask.count("1")
    pad = (-width) % 8
    value = int.from_bytes(packet, "big")
    if 8 * len(packet) != width + pad or value & ((1 << pad) - 1):
        raise ValueError("Invalid record size or padding")
    remaining = width - 2
    values = []
    for active, hi in zip(mask, highs, strict=True):
        if active == "0":
            values.append(1.0)
        else:
            remaining -= bits
            tick = (value >> (remaining + pad)) & levels
            if tick == 0:
                raise ValueError("Active sleeve has zero code")
            values.append(1.0 + tick * (hi - 1.0) / levels)
    return tuple(values)


def update_origins(receipt, before, after):
    """Translate panel origins by the native edit while retaining the received orientations."""
    docs = (receipt, before, after)
    if len({doc["properties"]["units_in_meter"] for doc in docs}) != 1:
        raise ValueError("Different panel placement units")
    panels, initial, final = (doc["pattern"]["panels"] for doc in docs)
    if panels.keys() != initial.keys() or panels.keys() != final.keys():
        raise ValueError("Different panel sets")
    out = deepcopy(receipt)
    for name in panels:
        vectors = [
            group[name].get("translation", ()) for group in (panels, initial, final)
        ]
        if any(len(v) != 3 or not all(isfinite(x) for x in v) for v in vectors):
            raise ValueError(f"Missing or invalid panel translation for {name}")
        out["pattern"]["panels"][name]["translation"] = [
            x + (b - a) for x, a, b in zip(*vectors, strict=True)
        ]
    return out


def length_bounds(bounds):
    lo, hi = bounds
    if not (isfinite(lo) and isfinite(hi) and lo < hi):
        raise ValueError("Invalid sleeve length range")
    return lo, hi


def pack_length_update(value, bounds):
    """Serialize six uniformly spaced bits of authorized sleeve length in one byte."""
    lo, hi = length_bounds(bounds)
    if not isfinite(value) or not lo <= value <= hi:
        raise ValueError("Length outside its shared template range")
    tick = round((value - lo) / (hi - lo) * LEVELS)
    return bytes([tick << 2])


def unpack_length_update(data, bounds):
    lo, hi = length_bounds(bounds)
    if len(data) != 1 or data[0] & 3:
        raise ValueError("Invalid length update or padding")
    return lo + (data[0] >> 2) * (hi - lo) / LEVELS


def pack_unilateral_edit(side, edition, length, bounds):
    """Store a length tick, source edition index and intended side in one byte."""
    if side not in ("left", "right") or edition not in (0, 1):
        raise ValueError("Expected a unilateral sleeve and one of two shared editions")
    payload = (
        pack_length_update(length, bounds)[0] | (edition << 1) | int(side == "right")
    )
    return bytes([payload])


def unpack_unilateral_edit(data, bounds):
    if len(data) != 1:
        raise ValueError("A unilateral edit record is exactly one byte")
    payload = data[0]
    length = unpack_length_update(bytes([payload & 0xFC]), bounds)
    return ("right" if payload & 1 else "left"), (payload >> 1) & 1, length
