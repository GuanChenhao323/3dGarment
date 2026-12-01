"""Three-bit response for known minimum edit multiplier and a bounded width observation."""

import math

from cuff_receipt_response import binding
from receive_cuff_grade import calibration_width
from test_cuff_wrist_memory import MIN_CHANGE, dimensions

LOWEST_EDIT = 0.925
TOLERANCE_MM = 3.0
CELL_MM = 2 * LOWEST_EDIT * TOLERANCE_MM


def radius(wrist):
    floor = LOWEST_EDIT * wrist
    separation = min(7 * CELL_MM, max(0.0, floor + 8 * CELL_MM - wrist))
    return separation / 2


def cell_number(x, wrist):
    return max(0, math.floor((x - LOWEST_EDIT * wrist) / CELL_MM))


def archive(revision, wrist, source, *, probe_allowed, calibrate):
    _, x = dimensions(source)
    if abs(x - wrist) <= 1e-5:
        if not probe_allowed:
            raise ValueError("The wrist-limited source needs a legal calibration")
        x = MIN_CHANGE * calibration_width(source, calibrate(), wrist)
    symbol = cell_number(x, wrist) % 8
    header = bytes([0xA0 + symbol])
    return header + binding(revision, wrist, header)


def recover(symbol, wrist, observed):
    origin = LOWEST_EDIT * wrist
    nearest = max(0, (cell_number(observed, wrist) - symbol) // 8)
    indices = {
        symbol,
        *(symbol + 8 * k for k in (max(0, nearest - 1), nearest, nearest + 1)),
    }

    def distance(n):
        a = max(wrist, origin + n * CELL_MM)
        b = max(wrist, origin + (n + 1) * CELL_MM)
        return max(a - observed, observed - b, 0.0), n

    return min(indices, key=distance)


def grade(record, revision, wrist, change, observed):
    if (
        len(record) != 17
        or not 0xA0 <= record[0] <= 0xA7
        or binding(revision, wrist, record[:1]) != record[1:]
    ):
        raise ValueError("Unknown record or different source revision")
    if not LOWEST_EDIT <= change <= 1.1 or not math.isfinite(observed) or observed <= 0:
        raise ValueError("Invalid edit or received width")
    n = recover(record[0] - 0xA0, wrist, observed)
    return max(wrist, (LOWEST_EDIT * wrist + (n + 0.5) * CELL_MM) / change)
