"""Archive a wrist-limited cuff response and grade its paired native CAD file."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from edit_repaired_cuff_fullness import apply_width, joints
from native_routing_edits import changed_geometry
from test_cuff_wrist_memory import MIN_CHANGE, dimensions, quantize, width_response
from test_hidden_sleeve_length import solver_hash

from sewable.core.pattern import load_garmentcode


def binding(source, wrist):
    if not math.isfinite(wrist) or wrist <= 0:
        raise ValueError("Expected a positive wrist circumference in millimetres")
    return hashlib.sha256((solver_hash(source) + float(wrist).hex()).encode()).digest()[
        :16
    ]


def calibration_width(source, calibration, wrist):
    a, b = (s["pattern"]["panels"] for s in (source, calibration))
    if a.keys() != b.keys() or any(
        a[n][k] != b[n][k]
        for n in a
        if not n.startswith(("sl_left_cuff_", "sl_right_cuff_"))
        for k in ("vertices", "edges")
    ):
        raise ValueError("Calibration changed non-cuff pieces")
    opening, width = dimensions(source)
    new_opening, calibrated = dimensions(calibration)
    if abs(width - wrist) > 1e-5 or abs(opening - new_opening) > 1e-5:
        raise ValueError(
            "Expected a wrist-limited original and its fixed-opening calibration"
        )
    return calibrated


def encode(source, calibration, wrist):
    tag = binding(source, wrist)
    code = quantize(
        calibration_width(source, calibration, wrist), wrist, wrist / MIN_CHANGE, 2
    )
    return bytes([0x90 | code]) + tag


def grade(source, packet, wrist, change, *, follow_sleeve=False):
    if (
        len(packet) != 17
        or packet[0] >> 2 != 0x90 >> 2
        or packet[1:] != binding(source, wrist)
    ):
        raise ValueError("Different source drawing, wrist or record format")
    if not MIN_CHANGE <= change <= 1:
        raise ValueError("Supported relative fullness edits range from 0.90 to 1.00")
    _, current = dimensions(source)
    if abs(wrist - current) > 1e-5:
        raise ValueError("Original circumference differs from the wrist limit")
    width = width_response(packet[0] & 3, wrist, change, 2)
    return write_width(source, current, width, follow_sleeve)


def write_width(source, current, width, follow_sleeve):
    if abs(width - current) <= 1e-8:
        return source
    cut = load_garmentcode(source)
    for side in ("left", "right"):
        upper, lower = joints(cut, side)
        cut = apply_width(cut, upper, lower, width)
    result, _ = changed_geometry(source, cut)
    if abs(dimensions(result)[1] - width) > 1e-5:
        raise ValueError("Native export failed to attain its requested circumference")
    if follow_sleeve:
        from place_graded_cuff import align_flounces, move_sleeves

        return move_sleeves(source, align_flounces(source, result))
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for mode in ("record", "grade"):
        cli = sub.add_parser(mode)
        cli.add_argument("source", type=Path)
        cli.add_argument("--wrist-mm", required=True, type=float)
        cli.add_argument("-o", type=Path, required=True)
        if mode == "record":
            cli.add_argument(
                "--calibration",
                required=True,
                type=Path,
                help="Native redraft at 0.90 times the authored fullness",
            )
        else:
            cli.add_argument("--record", required=True, type=Path)
            cli.add_argument("--change", required=True, type=float)
            cli.add_argument(
                "--follow-sleeve",
                action="store_true",
                help="Reposition the flounce and sleeve using the original attachment gap",
            )
    a = p.parse_args(argv)
    source = json.loads(a.source.read_bytes())
    if a.mode == "record":
        data = encode(source, json.loads(a.calibration.read_bytes()), a.wrist_mm)
    else:
        data = json.dumps(
            grade(
                source,
                a.record.read_bytes(),
                a.wrist_mm,
                a.change,
                follow_sleeve=a.follow_sleeve,
            ),
            allow_nan=False,
        ).encode()
    with a.o.open("xb") as f:
        f.write(data)


if __name__ == "__main__":
    main()
