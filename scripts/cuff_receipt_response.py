"""One wrist-floor flag and optional response bits bound to a stable garment revision."""

import hashlib
import math

from receive_cuff_grade import calibration_width
from test_cuff_wrist_memory import MIN_CHANGE, dimensions, quantize, width_response


WIDTH_STEP_MM = 2 * 3 * MIN_CHANGE


def packet(revision, wrist, source, *, probe_allowed, bits, calibrate, use_residue=False):
    if bits not in (0, 2) or not revision or not math.isfinite(wrist) or wrist <= 0:
        raise ValueError("Invalid archive protocol")
    _, w = dimensions(source)
    header = 0x80
    if use_residue:
        if bits != 2:
            raise ValueError("The dual protocol requires two payload bits")
        header = 0x8C + math.floor(w / WIDTH_STEP_MM + 0.5) % 4
    if probe_allowed and abs(w - wrist) <= 1e-5:
        header = 0x84
        if bits:
            y = calibration_width(source, calibrate(), wrist)
            header = 0x88 + quantize(y, wrist, wrist / MIN_CHANGE, bits)
    value = bytes([header])
    return value + binding(revision, wrist, value)


def binding(revision, wrist, value):
    return hashlib.sha256(
        revision.encode() + b"\0" + float(wrist).hex().encode() + value
    ).digest()[:16]


def read_width(record, revision, wrist, change, observed_width=None):
    if len(record) != 17 or record[1:] != binding(revision, wrist, record[:1]):
        raise ValueError("Unmatched garment revision or wrist")
    if not MIN_CHANGE <= change <= 1.1:
        raise ValueError("Unsupported fullness edit")
    h = record[0]
    if h == 0x80:
        return None
    if h == 0x84:
        return width_response(0, wrist, change, 0)
    if 0x88 <= h <= 0x8B:
        return width_response(h - 0x88, wrist, change, 2)
    if 0x8C <= h <= 0x8F:
        if observed_width is None or not math.isfinite(observed_width) or observed_width <= 0:
            return None
        symbol = h - 0x8C
        periods = math.floor((observed_width / WIDTH_STEP_MM - symbol) / 4 + 0.5)
        original_width = (symbol + 4 * periods) * WIDTH_STEP_MM
        return max(wrist, original_width / change)
    raise ValueError("Unknown cuff response format")
