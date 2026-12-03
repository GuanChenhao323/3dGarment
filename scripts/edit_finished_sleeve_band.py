"""Lengthen a symmetric sleeve and its rectangular cuff using one finished length."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from export_repair_spec import native_edges
from test_external_sleeve_length_handoffs import (
    MINIMUM_EDITED_REACH_MM,
    lengthen,
    measurements,
)

from sewable.core.pattern import load_garmentcode

BANDS = tuple(
    f"sl_{side}_cuff_{part}" for side in ("right", "left") for part in ("f", "b")
)
RIGHT = BANDS[0]


def band_heights(p):
    heights = {}
    for k in BANDS:
        panel = p.panels.get(k)
        if (
            panel is None
            or len(panel.vertices) != 4
            or len(panel.edges) != 4
            or any(e.kind != "line" for e in panel.edges)
        ):
            return None
        for a, b in panel.endpoints:
            delta = np.abs(panel.vertices[a] - panel.vertices[b])
            if min(delta) > 0.02 or max(delta) < 1e-6:
                return None
        heights[k] = float(np.ptp(panel.vertices[:, 1]))
    if (
        min(heights.values()) <= 0
        or max(heights.values()) - min(heights.values()) > 0.2
    ):
        return None
    return heights


def split_length(total, denominator, arm, cap):
    if (
        not all(math.isfinite(x) and x > 0 for x in (total, denominator, arm, cap))
        or total <= MINIMUM_EDITED_REACH_MM
    ):
        raise ValueError("Invalid finished length or source dimensions")
    body_branch = total / denominator
    cuff_room = total - MINIMUM_EDITED_REACH_MM
    if cuff_room <= cap:
        parameter = min(body_branch, cuff_room / (0.7 * arm))
    else:
        parameter = body_branch
    band = min(cap, 0.7 * arm * parameter)
    return max(MINIMUM_EDITED_REACH_MM, denominator * parameter - band), band


def edit(source, arm, total, *, cap=None, split=None):
    if not all(math.isfinite(v) and v > 0 for v in (arm, total)):
        raise ValueError("Expected positive finite arm and finished lengths")
    p = load_garmentcode(source)
    bands = band_heights(p)
    m = measurements(p, arm)
    if bands is None or not m:
        raise ValueError("Expected four matching rectangular cuff bands")
    if split:
        reach, height = split
        if not all(math.isfinite(v) and v > 0 for v in split):
            raise ValueError("Expected positive finite sleeve and band dimensions")
    elif cap is None:
        height = bands[RIGHT]
        reach = total - height
    else:
        reach, height = split
        if not all(math.isfinite(v) and v > 0 for v in split):
            raise ValueError("Expected positive finite sleeve and band dimensions")_length(total, m["right_sleeve_f"][1], arm, cap)
    out = lengthen(source, arm, reach, "fraction")
    if abs(height - bands[RIGHT]) < 1e-8:
        return out
    pat = load_garmentcode(out)
    for k in BANDS:
        panel = pat.panels[k]
        y = panel.vertices[:, 1]
        y[:] = y.min() + (y - y.min()) * height / bands[k]
        panel.sync_edges()
    return native_edges(out, pat)[0]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--arm-mm", type=float, required=True)
    p.add_argument("--finished-mm", type=float, required=True)
    p.add_argument("--band-cap-mm", type=float, required=True)
    a = p.parse_args()
    result = edit(read(a.source), a.arm_mm, a.finished_mm, cap=a.band_cap_mm)
    with a.out.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
