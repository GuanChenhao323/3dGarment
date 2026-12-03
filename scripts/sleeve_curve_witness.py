"""Restore cubic sleeve-cap handles in an endpoint frame using quantized source measurements."""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from sewable.core.geometry import CubicBezier

MARKS = np.array([[4 / 9, 2 / 9], [2 / 9, 4 / 9]])
SCALARS = {
    "keep": 0,
    "left_copy": 0,
    "sewn_length": 1,
    "one_mark": 1,
    "two_marks": 2,
    "two_controls": 2,
}


@dataclass
class CapFrame:
    origin: np.ndarray
    axes: np.ndarray
    chord: float
    reverse: bool

    @classmethod
    def from_edge(cls, edge, wrist):
        reverse = np.linalg.norm(edge.end - wrist) < np.linalg.norm(edge.start - wrist)
        origin, end = (edge.end, edge.start) if reverse else (edge.start, edge.end)
        chord = float(np.linalg.norm(end - origin))
        if chord == 0:
            raise ValueError("Zero cap chord")
        t = (end - origin) / chord
        n = np.array([-t[1], t[0]])
        if np.dot(wrist - origin, n) > 0:
            n = -n
        return cls(origin, np.stack([t, n]), chord, bool(reverse))

    def coordinates(self, edge):
        controls = np.asarray(edge.pts[1:3])
        if self.reverse:
            controls = controls[::-1]
        return (controls - self.origin) @ self.axes.T

    def apply(self, edge, coords):
        controls = self.origin + coords @ self.axes
        edge.pts[1:3] = list(controls[::-1] if self.reverse else controls)


def arc_length(coords, chord):
    return CubicBezier(np.zeros(2), coords[0], coords[1], np.array([chord, 0])).length()


def encode(method, coords, chord):
    if method == "sewn_length":
        values = [arc_length(coords, chord)]
    elif method == "one_mark":
        values = (MARKS @ coords[:, 1])[1:]
    elif method == "two_marks":
        values = MARKS @ coords[:, 1]
    elif method == "two_controls":
        values = coords[:, 1]
    else:
        return ()
    ticks = tuple(int(np.rint(v)) for v in values)
    if any(not -32768 <= n <= 32767 for n in ticks):
        raise ValueError("Millimetre value outside the signed 16-bit archive")
    return ticks


def nearest_length_handle(coords, chord, target):
    """Search both sides of the convex length minimum and use the smallest change."""
    base = coords[1, 1]
    work = coords.copy()

    def residual(d):
        work[1, 1] = base + d
        return arc_length(work, chord) - target

    if abs(residual(0)) <= 0.5:
        return base
    limit = 0.35 * chord
    min_x = minimize_scalar(residual, bounds=(-limit, limit), method="bounded").x
    points = (-limit, min_x, limit)
    candidates = list(points)
    for a, b in itertools.pairwise(points):
        if residual(a) * residual(b) < 0:
            candidates.append(brentq(residual, a, b))
    chosen = min(candidates, key=lambda d: (round(abs(residual(d)), 7), abs(d), d))
    return base + chosen


def restore(method, coords, chord, packet):
    out = coords.copy()
    if method == "sewn_length":
        out[1, 1] = nearest_length_handle(coords, chord, packet[0])
    elif method == "one_mark":
        b = MARKS[1]
        out[1, 1] = (packet[0] - b[0] * out[0, 1]) / b[1]
    elif method == "two_marks":
        out[:, 1] = np.linalg.solve(MARKS, np.asarray(packet))
    elif method == "two_controls":
        out[:, 1] = packet
    else:
        raise ValueError("Unknown archived curve measurement")
    return out
