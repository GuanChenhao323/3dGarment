"""Record a common cuff control for two known bodies and export edits on either native drawing."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from cuff_profile_code import (
    MIN_CHANGE,
    codebook,
    encode,
    encode_response,
    probe_codebook,
    width,
)
from receive_cuff_grade import calibration_width, write_width
from test_cuff_wrist_memory import dimensions
from test_hidden_sleeve_length import solver_hash


def context(drawings, wrists, fullness_range):
    lower, upper = fullness_range
    if (
        not all(math.isfinite(x) and x > 0 for x in (*wrists, lower, upper))
        or lower > upper
    ):
        raise ValueError("Invalid wrist or fullness range")
    profiles = []
    for drawing, wrist in zip(drawings, wrists, strict=True):
        opening, current = dimensions(drawing)
        if abs(current - wrist) > 1e-5:
            raise ValueError("Expected a wrist-limited bilateral cuff")
        profiles.append((opening, wrist))
    lo, hi = 1 / upper, min(MIN_CHANGE / lower, *(w / l for l, w in profiles))
    if hi <= lo:
        raise ValueError("No common interval of wrist-limited histories")
    fields = [solver_hash(d) for d in drawings] + [
        float(v).hex() for v in (*wrists, lower, upper)
    ]
    tag = hashlib.sha256(json.dumps(fields, separators=(",", ":")).encode()).digest()[
        :16
    ]
    return profiles, lo, hi, tag


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    for name in ("probe", "record", "grade"):
        s = sub.add_parser(name)
        s.add_argument("drawings", nargs=2, type=Path)
        s.add_argument("--wrists-mm", nargs=2, type=float, required=True)
        s.add_argument("--fullness-range", nargs=2, type=float, required=True)
        if name in ("probe", "record"):
            s.add_argument(
                "--policy",
                choices=("uniform-response", "first-release"),
                default="uniform-response",
            )
        if name == "probe":
            continue
        s.add_argument("-o", type=Path, required=True)
        if name == "record":
            src = s.add_mutually_exclusive_group(required=True)
            src.add_argument("--fullness", type=float)
            src.add_argument("--calibration", type=Path)
        else:
            s.add_argument("--record", type=Path, required=True)
            s.add_argument("--body", choices=(0, 1), type=int, required=True)
            s.add_argument("--change", type=float, required=True)
            s.add_argument("--follow-sleeve", action="store_true")
    a = p.parse_args(argv)
    drawings = [json.loads(path.read_bytes()) for path in a.drawings]
    profiles, lo, hi, tag = context(drawings, a.wrists_mm, a.fullness_range)
    if a.mode == "probe":
        body, _ = probe_codebook(lo, hi, profiles, 2, a.policy)
        print(json.dumps({"body": body, "change": MIN_CHANGE}))
        return
    if a.mode == "record":
        if a.calibration is not None:
            b, cells = probe_codebook(lo, hi, profiles, 2, a.policy)
            observed = calibration_width(
                drawings[b], json.loads(a.calibration.read_bytes()), a.wrists_mm[b]
            )
            prefix = 0x94 if a.policy == "first-release" else 0x98
            symbol = encode_response(observed, cells, profiles[b])
        else:
            if not math.isfinite(a.fullness) or a.fullness <= 0:
                raise ValueError("Invalid authored fullness")
            cells = codebook(lo, hi, profiles, 2, "joint")
            prefix = 0x94
            symbol = encode(1 / a.fullness, cells)
        data = bytes([prefix | symbol]) + tag
    else:
        packet = a.record.read_bytes()
        if (
            len(packet) != 17
            or packet[1:] != tag
            or packet[0] & 0xFC not in (0x94, 0x98)
        ):
            raise ValueError("Wrong record or pair of native drawings")
        if packet[0] & 0xFC == 0x98:
            _, cells = probe_codebook(lo, hi, profiles, 2, "uniform-response")
        else:
            cells = codebook(lo, hi, profiles, 2, "joint")
        if packet[0] & 3 >= len(cells):
            raise ValueError("Unknown symbol in matching record")
        if not MIN_CHANGE <= a.change <= 1.0:
            raise ValueError("Expected a multiplier from 0.90 to 1.00")
        z = cells[packet[0] & 3][1]
        profile = profiles[a.body]
        result = write_width(
            drawings[a.body], profile[1], width(z, profile, a.change), a.follow_sleeve
        )
        data = json.dumps(result, allow_nan=False).encode()
    with a.o.open("xb") as f:
        f.write(data)


if __name__ == "__main__":
    main()
