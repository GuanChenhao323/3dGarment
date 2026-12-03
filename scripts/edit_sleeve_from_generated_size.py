"""Transfer a generator's sleeve size into a topology-preserving edit of an incoming cut."""

import argparse
import json
from pathlib import Path

import numpy as np
from edit_matched_cap_intents import read
from score_generated_aipparel_sleeves import diameter
from sleeve_length_feedback import decode_feasible_residue
from test_external_sleeve_length_handoffs import (
    MINIMUM_EDITED_REACH_MM,
    NAMES,
    lengthen,
    measurements,
)

from sewable.core.pattern import load_garmentcode


def transfer_size(source, generated, arm, *, length_message=None):
    p = load_garmentcode(source)
    q = load_garmentcode(generated)
    m = measurements(p, arm)
    if not m or any(k not in q.panels for k in NAMES):
        return None, {"size_status": "missing_sleeve_or_landmark"}
    old = m["right_sleeve_f"][0]
    calibration = lengthen(source, arm, old + 50, "fraction")
    trial = load_garmentcode(calibration)
    estimates = []
    for name in NAMES:
        before = diameter(p.panels[name])[0]
        step = diameter(trial.panels[name])[0] - before
        if step <= 1e-6:
            return None, {"size_status": "insensitive_panel"}
        estimates.append((diameter(q.panels[name])[0] - before) * 50 / step)
    delta = float(np.median(estimates))
    bounded = max(0.0, min(2 * arm, delta))
    desired = old + bounded
    info = {
        "size_status": "scored",
        "transfer_delta_mm": bounded,
        "clamped": int(bounded != delta),
        "panel_spread_mm": max(estimates) - min(estimates),
    }
    if length_message is not None:
        bits, symbol = length_message
        prediction = desired
        desired = decode_feasible_residue(
            symbol, bits, prediction, MINIMUM_EDITED_REACH_MM
        )
        info.update(
            predicted_reach_mm=prediction,
            requested_reach_mm=desired,
            length_bits=bits,
            length_symbol=symbol,
        )
    changed = lengthen(source, arm, desired, "fraction")
    if length_message is not None:
        actual = measurements(load_garmentcode(changed), arm)["right_sleeve_f"][0]
        info.update(actual_reach_mm=actual, transfer_delta_mm=actual - old)
    return changed, info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "generated", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--arm-mm", required=True, type=float)
    p.add_argument(
        "--length-message",
        type=int,
        nargs=2,
        metavar=("BITS", "SYMBOL"),
        help="Decode a designer-supplied right-front reach residue near the predicted length",
    )
    a = p.parse_args()
    if a.arm_mm <= 0:
        raise ValueError("Arm length must be positive")
    cut, measure = transfer_size(
        read(a.source), read(a.generated), a.arm_mm, length_message=a.length_message
    )
    if cut is None:
        raise ValueError(measure["size_status"])
    with a.out.open("x") as f:
        json.dump(cut, f, allow_nan=False)
    print(json.dumps(measure))
